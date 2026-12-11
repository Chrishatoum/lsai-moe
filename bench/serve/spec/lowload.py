"""Write matched gpt-oss throughput and decode-latency differences for one block."""
import csv
import sys
from pathlib import Path

from bench.parse import header
from bench.serve.latency.report import metric


def summarize(job, first):
    points = {}
    for path in Path("results/logs").glob(f"serve-{job}_*.out"):
        text = path.read_text(errors="replace")
        h = header(text)
        if not h or h["conc"] == "-":
            continue
        c, seed = int(h["conc"]), int(h["rep"])
        count = c * 2
        if (h["model"] != "openai/gpt-oss-120b" or not text.rstrip().endswith("bench exit 0")
                or metric(text, "Successful requests") != count or metric(text, "Failed requests") != 0
                or metric(text, "Total generated tokens") != count * 512):
            raise ValueError(f"Incomplete measurement: {path}")
        key = (c, seed, h["lever"])
        if key in points:
            raise ValueError(f"Duplicate measurement: {key}")
        points[key] = (metric(text, "Output token throughput (tok/s)") / int(h["gpus"]),
                       metric(text, "P50 TPOT (ms)"))
    rows = []
    for c in (8, 32):
        for seed in (first, first + 1):
            base, spec = (points[c, seed, lever] for lever in ("cudagraph", "cudagraph,spec"))
            rows.append([c, seed, base[0], spec[0], spec[0] / base[0], base[1], spec[1]])
    with Path(f"results/{job}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["concurrency", "seed", "baseline_tok_s_gpu", "eagle3_tok_s_gpu",
                    "throughput_ratio", "baseline_p50_tpot_ms", "eagle3_p50_tpot_ms"])
        w.writerows(rows)


if __name__ == "__main__":
    summarize(sys.argv[1], int(sys.argv[2]))
