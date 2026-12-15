"""Summarize one Slurm array, including missing points and failed repeats."""
import argparse
import csv
import re
import statistics
import sys
from pathlib import Path

from run import POINTS, REPEATS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from parse import serve


def metric(text, label):
    match = re.search("^" + re.escape(label) + r":\s*([\d.]+)", text, re.M)
    return float(match[1]) if match else None


def read_point(path, row):
    text = path.read_text(errors="replace")
    header = re.search(r"^(BENCH|SMOKE) (.+)$", text, re.M)
    if not header:
        return dict(row, status="incomplete")
    meta = dict(field.split("=", 1) for field in header[2].split())
    row = serve(dict(row, **meta), text)
    row["completed"] = metric(text, "Successful requests")
    if (row["status"] != "ok" or row["completed"] != int(meta["n"])
            or row["failed_reqs"] != 0 or "bench exit 0" not in text
            or any(row.get(key) is None for key in ("p50_ttft_ms", "p99_ttft_ms"))):
        row["status"] = "failed/incomplete"
    return row


def summarize(batch, mode, logs, output):
    rows = []
    complete = True
    reps = 1 if mode == "smoke" else REPEATS
    for index, (workload, cache) in enumerate(POINTS):
        stem = f"prefix-{batch}_{index}-a"
        attempts = [int(p.name.split(stem)[1].split("-")[0]) for p in logs.glob(stem + "*-start")]
        attempt = max(attempts, default=0)
        group = []
        for rep in range(1, reps + 1):
            path = logs / f"{stem}{attempt}-r{rep}.out"
            row = dict(point=index, rep=rep, gpus=4, workload=workload, cache=int(cache))
            row = read_point(path, row) if path.exists() else dict(row, status="missing")
            if row.get("mode", mode) != mode:
                raise ValueError("Array mode differs from requested mode")
            rows.append(row)
            group.append(row)
        valid = all(r["status"] == "ok" for r in group)
        complete &= valid
        label = f"{workload} cache={int(cache)}"
        if valid:
            throughput = statistics.mean(r["out_tok_s_gpu"] for r in group)
            median = statistics.mean(r["p50_ttft_ms"] for r in group)
            tail = statistics.mean(r["p99_ttft_ms"] for r in group)
            print(f"{label}: {throughput:.1f} tok/s/GPU, mean per-run p50/p99 TTFT {median:.1f}/{tail:.1f} ms")
        else:
            print(f"{label}: " + ", ".join(r["status"] for r in group))
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    return complete


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batch", type=int)
    cli.add_argument("mode", choices=["full", "smoke"])
    args = cli.parse_args()
    target = Path(f"results/prefix-{args.batch}.csv")
    ok = summarize(args.batch, args.mode, Path("results/logs"), target)
    print(target)
    sys.exit(0 if ok else 1)
