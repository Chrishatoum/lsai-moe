"""Compare copy and active-GPU throughput using the exact vLLM log values."""
import argparse
import csv
import re
from pathlib import Path
from statistics import mean

from bench.parse import header, serve
from bench.serve.tp.run import MODELS


def summarize(job, attempt, root=Path("results")):
    rows = []
    for name, (model, baseline_job) in MODELS.items():
        for tp in (1, 2, 4):
            stem = f"prefix-{baseline_job}_0-a0" if tp == 4 else f"tp-{job}-a{attempt}-{name}-{tp}"
            group = []
            for rep in (1, 2):
                path = root / "logs" / f"{stem}-r{rep}.out"
                text = path.read_text(errors="replace") if path.exists() else ""
                expected = dict(model=model, gpus=str(tp), workload="distinct", cache="0", mode="full",
                                rate="inf", rep=str(rep), n="512", lever="cudagraph", **{"in": "1024", "out": "512"})
                meta = header(text) or {}
                row = dict(model=model, tp=tp, rep=rep, source=path.name, status="incomplete")
                metrics = serve({"gpus": tp}, text)
                throughput = re.search(r"^Output token throughput \(tok/s\):\s+([\d.]+)", text, re.M)
                if (all(meta.get(k) == v for k, v in expected.items()) and metrics["status"] == "ok"
                        and metrics["failed_reqs"] == 0 and throughput and re.search(r"^bench exit 0$", text, re.M)
                        and re.search(r"^Successful requests:[ \t]+512\s*$", text, re.M)):
                    speed = float(throughput[1])
                    row.update(status="ok", tok_s_copy=speed, tok_s_gpu=speed / tp,
                               p99_ttft_ms=metrics["p99_ttft_ms"], p99_tpot_ms=metrics["p99_tpot_ms"])
                    group.append(speed)
                rows.append(row)
            if len(group) == 2:
                print(f"{name} TP{tp}: {mean(group):.1f} output tok/s/copy, {mean(group)/tp:.1f} tok/s/GPU")
            else:
                print(f"{name} TP{tp}: {len(group)}/2 valid repeats; inspect the case and server logs.")
    dest = root / f"tp-{job}-a{attempt}.csv"
    with dest.open("w", newline="") as file:
        writer = csv.DictWriter(file, ["model", "tp", "rep", "source", "status", "tok_s_copy",
                                      "tok_s_gpu", "p99_ttft_ms", "p99_tpot_ms"])
        writer.writeheader()
        writer.writerows(rows)
    print(dest)
    return all(r["status"] == "ok" for r in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=int)
    parser.add_argument("--attempt", type=int, default=0)
    args = parser.parse_args()
    raise SystemExit(0 if summarize(args.job, args.attempt) else 1)
