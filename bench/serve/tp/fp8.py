"""Compare native Qwen3 FP8 weights with a same-node BF16 control."""
import argparse
import csv
import re
from pathlib import Path
from statistics import mean

from bench.parse import header, serve
from bench.serve.latency.report import metric
from bench.serve.prefix.run import run_case
from bench.serve.tp.run import MODELS

MODEL = MODELS["qwen"][0]
FP8 = MODEL + "-FP8"
ORDER = (("bf16", "fp8"), ("fp8", "bf16"))


def run(temp, job, attempt, tp):
    from huggingface_hub import snapshot_download

    # Stage weights before starting the readiness timer. HF locks shared cache files.
    print("Staging", snapshot_download(FP8, max_workers=8))
    for rep, pair in enumerate(ORDER, 1):
        for arm in pair:
            stem = f"fp8-tp{tp}-{job}-a{attempt}-{arm}"
            print(stem, "repeat", rep)
            run_case(temp, MODEL, "full", "distinct", False, tp, tp, job, attempt, stem,
                     repeat=rep, fp8_weights=FP8 if arm == "fp8" else None)


def complete(text, count):
    return (metric(text, "Successful requests") == count and metric(text, "Failed requests") == 0
            and metric(text, "Maximum request concurrency") == 256
            and metric(text, "Total input tokens") == count * 1024
            and metric(text, "Total generated tokens") == count * 512)


def read_case(path, tp, rep, arm):
    def read(ext):
        log = path.with_suffix(ext)
        return log.read_text(errors="replace") if log.exists() else ""

    text = read(".out")
    meta = header(text) or {}
    checkpoint = FP8 if arm == "fp8" else MODEL
    expected = dict(model=MODEL, gpus=str(tp), rep=str(rep), cache="0", workload="distinct",
                    rate="inf", mode="full", n="512", lever="cudagraph", **{"in": "1024", "out": "512"})
    if arm == "fp8":
        expected.update(checkpoint=FP8, lever="cudagraph,fp8w")
    quant = "fp8" if arm == "fp8" else "None"
    config = next((line for line in read(".server").splitlines() if "Initializing a V1 LLM engine" in line), "")
    fields = [f"model='{checkpoint}'", f"tokenizer='{MODEL}'", f"tensor_parallel_size={tp},",
              f"quantization={quant},", "dtype=torch.bfloat16", "kv_cache_dtype=auto",
              "enable_prefix_caching=False", "enforce_eager=False"]
    row = dict(tp=tp, rep=rep, weights=arm, checkpoint=checkpoint, source=path.name, status="incomplete")
    speed = metric(text, "Output token throughput (tok/s)")
    metrics = serve({"gpus": tp}, text)
    latency = {f"p{p}_{m}_ms": metrics.get(f"p{p}_{m}_ms")
               for p in (50, 99) for m in ("ttft", "tpot", "itl")}
    if (all(meta.get(k) == v for k, v in expected.items()) and all(f in config for f in fields)
            and complete(read(".warm"), 256) and complete(text, 512)
            and re.search(r"^bench exit 0$", text, re.M) and speed and None not in latency.values()):
        row.update(status="ok", tok_s_copy=speed, tok_s_gpu=speed / tp, **latency)
    return row


def summarize(job, attempt, tp, root=Path("results")):
    stem = f"fp8-tp{tp}-{job}-a{attempt}"
    rows = []
    ratios = []
    for rep, order in enumerate(ORDER, 1):
        pair = {arm: read_case(root / "logs" / f"{stem}-{arm}-r{rep}.out", tp, rep, arm) for arm in order}
        if all(row["status"] == "ok" for row in pair.values()):
            ratio = pair["fp8"]["tok_s_copy"] / pair["bf16"]["tok_s_copy"]
            pair["fp8"]["fp8_over_bf16"] = ratio
            ratios.append(ratio)
        rows.extend(pair.values())
    output = root / f"{stem}.csv"
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    print(output)
    if len(ratios) != len(ORDER):
        print("Incomplete comparison. Inspect the warmup, server and benchmark logs.")
        return False
    for arm in ORDER[0]:
        speed = mean(row["tok_s_copy"] for row in rows if row["weights"] == arm)
        print(f"TP{tp} {arm}: {speed:.2f} output tok/s/copy, {speed/tp:.2f} tok/s/GPU")
    print(f"Mean paired FP8/BF16 throughput ratio: {mean(ratios):.3f}")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tp", type=int, choices=[1, 2])
    parser.add_argument("job")
    parser.add_argument("--attempt", type=int, default=0)
    parser.add_argument("--run", type=Path, metavar="TEMP_DIR", help="run benchmarks before summarizing")
    args = parser.parse_args()
    if args.run:
        run(args.run, args.job, args.attempt, args.tp)
    raise SystemExit(0 if summarize(args.job, args.attempt, args.tp) else 1)
