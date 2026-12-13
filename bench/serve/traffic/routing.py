"""Compare prefix locality and load balance with a fixed node-wide request cap."""
import asyncio
import random
import sys
import time
from statistics import mean

from .common import corpus, payload, percentile, read, record, write_csv

POLICIES = ("roundrobin", "least", "hash", "bounded")
PREFIXES, PREFIX_LEN, INPUT, OUTPUT = 512, 768, 1024, 512
CONCURRENCY, WARM, COUNT = 256, 768, 1536
KV_BYTES = 24 * 1024**3


def trace(ids, seed, skew):
    rng = random.Random(seed)
    # Give each prefix a balanced, deterministic home independent of popularity.
    offset = seed * 73
    prefixes, seen = [], set()
    while len(prefixes) < PREFIXES:
        block = tuple(ids[offset:offset+16])
        if offset + PREFIX_LEN > len(ids):
            raise ValueError("Corpus too short")
        if block not in seen:
            seen.add(block)
            prefixes.append(ids[offset:offset+PREFIX_LEN])
        offset += PREFIX_LEN
    starts = rng.sample(range(offset, len(ids) - (INPUT-PREFIX_LEN)), WARM + COUNT)
    keys = []
    for n in (WARM, COUNT):
        hot = n * 35 // 100 if skew else 0
        part = [0]*hot + [rng.randrange(int(skew), PREFIXES) for _ in range(n-hot)]
        rng.shuffle(part)
        keys.extend(part)
    return [(key, prefixes[key] + ids[s:s+INPUT-PREFIX_LEN]) for key, s in zip(keys, starts)]


def choose(policy, index, key, active):
    n = len(active)
    if policy == "tp4":
        return 0
    if policy == "roundrobin":
        return index % n
    home = key % n
    if policy == "hash":
        return home
    least = min(range(n), key=lambda i: (active[i], (i-index) % n))
    if policy == "least":
        return least
    if policy != "bounded":
        raise ValueError(policy)
    # Prefer locality until the home has eight more in-flight requests.
    return home if active[home] < active[least] + 8 else least


async def run_phase(client, urls, policy, bodies):
    active = [0] * len(urls)
    gate = asyncio.Semaphore(CONCURRENCY)
    start = time.perf_counter()

    async def send(i, key, body):
        async with gate:
            replica = choose(policy, i, key, active)
            active[replica] += 1
            sent = time.perf_counter()
            try:
                async with client.post(urls[replica], data=body) as response:
                    if response.status != 200:
                        raise RuntimeError((response.status, (await response.text())[:500]))
                    result = await response.json()
                end = time.perf_counter()
            finally:
                active[replica] -= 1
            usage, timing = result["usage"], result["metrics"]
            if (usage["prompt_tokens"], usage["completion_tokens"]) != (INPUT, OUTPUT):
                raise ValueError(usage)
            cached = usage["prompt_tokens_details"]["cached_tokens"]
            if not 0 <= cached <= INPUT:
                raise ValueError(cached)
            return dict(index=i, key=key, replica=replica, cached=cached, sent=sent-start,
                        end=end-start, queue=timing["queue_time_ms"],
                        ttft=timing["queue_time_ms"] + timing["time_to_first_token_ms"],
                        tpot=timing["mean_itl_ms"])
    return await asyncio.gather(*(send(i, *item) for i, item in enumerate(bodies)))


def summarize(rows, seed, policy, pattern):
    n = 1 if policy == "tp4" else 4
    if len(rows) != COUNT or any(r["index"] != i for i, r in enumerate(rows)):
        raise ValueError("Incomplete routing point")
    counts = [sum(r["replica"] == i for r in rows) for i in range(n)]
    busy = [sum(r["end"]-r["sent"] for r in rows if r["replica"] == i) for i in range(n)]
    duration = max(r["end"] for r in rows)
    return dict(seed=seed, policy=policy, pattern=pattern, concurrency=CONCURRENCY, count=COUNT,
                tok_s_gpu=round(COUNT*OUTPUT/duration/4, 2),
                hit_pct=round(100*mean(r["cached"] for r in rows)/INPUT, 3),
                full_prefix_pct=round(100*mean(r["cached"] >= PREFIX_LEN for r in rows), 3),
                max_count_over_mean=round(max(counts)/mean(counts), 3),
                max_inflight_over_mean=round(max(busy)/mean(busy), 3),
                p99_queue_ms=percentile([r["queue"] for r in rows], 99),
                **{f"p{p}_{m}_ms": percentile([r[m] for r in rows], p)
                   for m in ("ttft", "tpot") for p in (50, 99)})


def cases(seed, topology):
    policies = ("tp4",) if topology == "tp4" else POLICIES
    points = [(p, w) for w in ("uniform", "hot") for p in policies]
    return points if seed == 1 else points[::-1]


async def run(job, seed, topology):
    from .server import servers
    label = f"{job}-{topology}"
    ids = corpus()
    flags = ["--max-model-len", "1664", "--max-num-seqs", str(CONCURRENCY),
             "--enable-prefix-caching", "--kv-cache-memory-bytes", str(KV_BYTES),
             "--enable-per-request-metrics", "--enable-prompt-tokens-details"]
    async with servers(label, 1 if topology == "tp4" else 4, flags) as (client, urls):
        for policy, pattern in cases(seed, topology):
            tag = f"{job}-{policy}-{pattern}"
            print("Starting", tag, flush=True)
            bodies = [(key, payload(tokens, OUTPUT, cache_salt=tag))
                      for key, tokens in trace(ids, seed, pattern == "hot")]
            warm = await run_phase(client, urls, policy, bodies[:WARM])
            record(tag+"-warm", warm)
            rows = await run_phase(client, urls, policy, bodies[WARM:])
            record(tag, rows)
            print(summarize(rows, seed, policy, pattern), flush=True)


def report(job, seed):
    rows = [summarize(read(f"{job}-{p}-{w}"), seed, p, w)
            for t in ("tp4", "replicas") for p, w in cases(seed, t)]
    write_csv(job, rows)


if __name__ == "__main__":
    job, seed, mode = sys.argv[1:]
    if mode == "report":
        report(job, int(seed))
    else:
        asyncio.run(run(job, int(seed), mode))
