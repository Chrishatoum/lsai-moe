"""Validate one complete paired Qwen3 sweep and report measured dispatch modes."""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

from bench.parse import header
from bench.serve.latency.report import metric

ARMS = {"cudagraph": 0, "cudagraph,spec": 5, "cudagraph,spec2": 2,
        "cudagraph,spec,cg1024": 5}
LOADS = (32, 64, 80, 96, 128)


def measurement(text, seed):
    h = header(text)
    c, lever = int(h["conc"]), h["lever"]
    k = ARMS[lever]
    speed = metric(text, "Output token throughput (tok/s)")
    acceptance = metric(text, "Acceptance rate (%)")
    tpot = metric(text, "P50 TPOT (ms)")
    if (h["model"] != "Qwen/Qwen3-30B-A3B" or int(h["rep"]) != seed or c not in LOADS
            or h["gpus"] != "4" or not text.rstrip().endswith("bench exit 0")
            or metric(text, "Successful requests") != 2 * c or metric(text, "Failed requests") != 0
            or metric(text, "Total input tokens") != 2 * c * 1024
            or metric(text, "Total generated tokens") != 2 * c * 512
            or not speed or not tpot or bool(k) != (acceptance is not None)):
        raise ValueError("Incomplete benchmark or wrong workload")

    modes = Counter()
    mixed = 0
    for line in text.splitlines():
        if line.startswith("DISPATCH "):
            _, uniform, requests, tokens, padded, mode, count = line.split()
            if uniform == "1":
                if int(tokens) != int(requests) * (k + 1) or mode not in ("FULL", "PIECEWISE", "NONE"):
                    raise ValueError("Unexpected decode width or graph mode")
                modes[mode] += int(count)
            else:
                mixed += int(count)
    total = sum(modes.values())
    if not total:
        raise ValueError("No uniform decode steps")
    return dict(lever=lever, concurrency=c, seed=seed, drafts=k, tok_s_gpu=speed / 4,
                p50_tpot_ms=tpot, p99_tpot_ms=metric(text, "P99 TPOT (ms)"),
                p99_ttft_ms=metric(text, "P99 TTFT (ms)"), acceptance_pct=acceptance,
                acceptance_length=metric(text, "Acceptance length"),
                full=modes["FULL"], piecewise=modes["PIECEWISE"], no_graph=modes["NONE"],
                mixed_or_prefill=mixed, decode_graph_pct=100 * (total - modes["NONE"]) / total)


def report(job, seed, root=Path("results")):
    rows = {}
    for path in sorted((root / "logs").glob(f"serve-{job}_*.out")):
        try:
            row = measurement(path.read_text(errors="replace"), seed)
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid point {path}: {exc}") from exc
        key = row["concurrency"], row["lever"]
        if key in rows:
            raise ValueError(f"Duplicate {key}")
        rows[key] = row
    ordered = [rows[c, arm] for c in LOADS for arm in ARMS]
    for row in ordered:
        base = rows[row["concurrency"], "cudagraph"]
        row["vs_baseline"] = row["tok_s_gpu"] / base["tok_s_gpu"]
    with (root / f"{job}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(ordered[0]))
        writer.writeheader()
        writer.writerows(ordered)
    for c in LOADS:
        default, extended = (rows[c, arm] for arm in ("cudagraph,spec", "cudagraph,spec,cg1024"))
        print(f"{c}: 5 drafts, graph coverage {default['decode_graph_pct']:.1f}% -> "
              f"{extended['decode_graph_pct']:.1f}%, "
              f"{extended['tok_s_gpu'] / default['tok_s_gpu']:.3f}x throughput")


if __name__ == "__main__":
    report(sys.argv[1], int(sys.argv[2]))
