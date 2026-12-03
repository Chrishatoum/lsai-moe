"""Report both repeats and select the best qualifying measured throughput."""
import argparse
import csv
import re
import statistics
from pathlib import Path

from bench.parse import serve

RATES = (4, 8, 16, 24, 32, 40)
COUNT = 2048
TTFT, TPOT = 1000, 50  # ms, p99
MIN_FRACTION = 0.90


def metric(text, label):
    match = re.search("^" + re.escape(label) + r":[ \t]+([\d.]+)", text, re.M)
    return float(match[1]) if match else None


def summarize(job, attempt, root=Path("results")):
    rows, eligible = [], []
    for rate in RATES:
        pair = []
        for rep in (1, 2):
            path = root / "logs" / f"latency-{job}-a{attempt}-{rate}-r{rep}.out"
            text = path.read_text(errors="replace") if path.exists() else ""
            meta = dict(job=job, attempt=attempt, gpus=4, rate=rate, rep=rep)
            header = re.search(r"^BENCH (.+)$", text, re.M)
            if header:
                meta.update(field.split("=", 1) for field in header[1].split())
            row = serve(meta, text)
            row.update(completed=metric(text, "Successful requests"), achieved_rps=metric(text, "Request throughput (req/s)"),
                       tok_s_copy=metric(text, "Output token throughput (tok/s)"))
            metrics = ("completed", "failed_reqs", "achieved_rps", "tok_s_copy", "p99_ttft_ms", "p99_tpot_ms")
            complete = (header and re.search(r"^bench exit 0$", text, re.M)
                        and all(row.get(k) is not None for k in metrics)
                        and row["completed"] + row["failed_reqs"] == COUNT)
            if not complete:
                row.update(status="incomplete", qualifies=False)
            else:
                row["qualifies"] = (row["completed"] == COUNT and row["failed_reqs"] == 0
                                    and row["achieved_rps"] >= MIN_FRACTION * rate
                                    and row["p99_ttft_ms"] <= TTFT and row["p99_tpot_ms"] <= TPOT)
            rows.append(row)
            pair.append(row)
        if all(r["qualifies"] for r in pair):
            eligible.append((statistics.mean(r["tok_s_copy"] for r in pair), rate))
    output = root / f"latency-{job}-a{attempt}.csv"
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    print(output)
    if any(r["status"] == "incomplete" for r in rows):
        print("Incomplete sweep; see per-repeat status in CSV.")
        return False
    if eligible:
        throughput, rate = max(eligible)
        print(f"Best measured throughput meeting both targets: {throughput:.1f} output tok/s "
              f"({throughput/4:.1f} tok/s/GPU) at {rate} offered req/s")
    else:
        print("No tested rate qualified across both repeats.")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=int)
    parser.add_argument("--attempt", type=int, default=0)
    args = parser.parse_args()
    raise SystemExit(0 if summarize(args.job, args.attempt) else 1)
