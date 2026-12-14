"""Paired, open-loop replay of short and long prompts on one TP4 server."""
import asyncio
import json
import random
import sys
import time
from statistics import mean

from .common import corpus, payload, percentile, read, record, write_csv

RATE, COUNT, OUTPUT = 12, 800, 128
SHORT, LONG = 256, 16384
MIXES = (0, 5, 10, 25)
BUDGETS = (2048, 8192, 32768)


def trace(ids, seed, percent):
    rng = random.Random(seed)
    # Nested mixes convert a subset of the same arrivals into long requests.
    order = rng.sample(range(COUNT), COUNT)
    starts = rng.sample(range(len(ids)-LONG), COUNT)
    times = [0.]
    for _ in range(COUNT-1):
        times.append(times[-1] + rng.expovariate(RATE))
    scale = (COUNT-1) / RATE / times[-1]
    for i, start in enumerate(starts):
        length = LONG if order[i] < COUNT*percent//100 else SHORT
        yield times[i]*scale, ids[start:start+length]


def body(tokens):
    return payload(tokens, OUTPUT, stream=True, stream_options={"include_usage": True},
                   return_token_ids=True)


async def request(client, url, index, due, length, data):
    sent = time.perf_counter()
    arrivals = []
    bundles = []
    usage = None
    done = False
    async with client.post(url, data=data) as response:
        if response.status != 200:
            raise RuntimeError((response.status, (await response.text())[:500]))
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            now = time.perf_counter()
            chunk = line[5:].strip()
            if chunk == b"[DONE]":
                done = True
                break
            event = json.loads(chunk)
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                tokens = choice.get("token_ids") or []
                # vLLM can merge pending deltas even with stream_interval=1.
                # Only the arrival of the whole event is observable by the client.
                if len(tokens) > 1:
                    bundles.append((len(arrivals), len(tokens)))
                arrivals.extend([now] * len(tokens))
    if (not done or not usage or usage["prompt_tokens"] != length
            or usage["completion_tokens"] != OUTPUT or len(arrivals) != OUTPUT):
        raise ValueError(f"Bad stream {index}: {usage}, received {len(arrivals)} tokens")
    return dict(index=index, length=length, lag_ms=1000*(sent-due), bundles=bundles,
                ttft_ms=1000*(arrivals[0]-sent), end_s=time.perf_counter()-due,
                gaps_us=[round((b-a)*1e6) for a, b in zip(arrivals, arrivals[1:])])


async def replay(client, url, items):
    # Prepare HTTP bodies before starting the clock. Never wait for a completion
    # to release the next arrival, even when the server queues requests.
    start = time.perf_counter()
    tasks = []
    for index, (offset, length, data) in enumerate(items):
        due = start + offset
        await asyncio.sleep(max(0, due-time.perf_counter()))
        tasks.append(asyncio.create_task(request(client, url, index, due, length, data)))
    rows = await asyncio.gather(*tasks)
    for row, (offset, _, _) in zip(rows, items):
        row["arrival_s"] = offset
    return rows


def summarize(rows, seed, budget, mix):
    if (len(rows) != COUNT or sum(r["length"] == LONG for r in rows) != COUNT*mix//100
            or any(r["index"] != i or len(r["gaps_us"]) != OUTPUT-1 or
                   r["length"] not in (SHORT, LONG) for i, r in enumerate(rows))):
        raise ValueError("Incomplete mixed workload")
    duration = max(r["arrival_s"] + r["end_s"] for r in rows)
    for label, length in (("short", SHORT), ("long", LONG)):
        group = [r for r in rows if r["length"] == length]
        if not group:
            continue
        gaps, event_gaps = [], []
        for row in group:
            # Old, single-token-only logs have no bundles field.
            within = {i for start, size in row.get("bundles", [])
                      for i in range(start, start + size - 1)}
            gaps.extend(gap/1000 for gap in row["gaps_us"])
            event_gaps.extend(gap/1000 for i, gap in enumerate(row["gaps_us"]) if i not in within)
        tpots = [mean(r["gaps_us"])/1000 for r in group]
        worst = [max(r["gaps_us"])/1000 for r in group]
        yield dict(seed=seed, budget=budget, long_pct=mix, kind=label, count=len(group),
                   offered_rps=RATE, node_rps=round(COUNT/duration, 3),
                   total_tok_s_gpu=round(COUNT*OUTPUT/duration/4, 2),
                   class_tok_s_gpu=round(len(group)*OUTPUT/duration/4, 2),
                   p99_launch_lag_ms=percentile([r["lag_ms"] for r in group], 99),
                   p99_max_gap_ms=percentile(worst, 99),
                   bundled_gaps=len(gaps)-len(event_gaps),
                   p99_event_gap_ms=percentile(event_gaps, 99) if event_gaps else None,
                   **{f"p{p}_{key}_ms": percentile(values, p)
                      for key, values in (("ttft", [r["ttft_ms"] for r in group]),
                                          ("tpot", tpots), ("itl", gaps)) for p in (50, 99)})


async def run(job, seed, budget):
    from .server import servers
    label = f"{job}-b{budget}"
    ids = corpus()
    flags = ["--max-model-len", str(LONG+OUTPUT+128), "--no-enable-prefix-caching",
             "--max-num-batched-tokens", str(budget), "--enable-chunked-prefill",
             "--stream-interval", "1"]
    async with servers(label, 1, flags) as (client, urls):
        # Prime both shapes before each point without charging the measured trace.
        warm = [(0., size, body(ids[100*i:100*i+size]))
                for i, size in enumerate([SHORT]*32 + [LONG]*4)]
        for mix in MIXES if seed == 1 else MIXES[::-1]:
            tag = f"{label}-m{mix}"
            print("Starting", tag, flush=True)
            items = [(t, len(tokens), body(tokens)) for t, tokens in trace(ids, seed, mix)]
            record(tag+"-warm", await replay(client, urls[0], warm))
            rows = await replay(client, urls[0], items)
            record(tag, rows)
            for summary in summarize(rows, seed, budget, mix):
                print(summary, flush=True)


def report(job, seed):
    summaries = []
    for mix in MIXES:
        expected = None
        for budget in BUDGETS:
            rows = read(f"{job}-b{budget}-m{mix}")
            schedule = [(r["arrival_s"], r["length"]) for r in rows]
            if expected is not None and schedule != expected:
                raise ValueError("Unpaired arrivals across budgets")
            expected = schedule
            summaries.extend(summarize(rows, seed, budget, mix))
    write_csv(job, summaries)


if __name__ == "__main__":
    job, seed, mode = sys.argv[1:]
    if mode == "report":
        report(job, int(seed))
    else:
        asyncio.run(run(job, int(seed), int(mode)))
