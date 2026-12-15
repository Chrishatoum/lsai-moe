"""Compare measured EAGLE-3 throughput with ordinary decoding at each load."""
import argparse
import csv
from pathlib import Path
from statistics import mean

from bench.parse import header, serve
from bench.serve.latency.report import metric


def summarize(job, model, root=Path("results")):
    points = {}
    for path in (root / "logs").glob(f"serve-{job}_*.out"):
        text = path.read_text(errors="replace")
        h = header(text)
        if not h or h.get("model") != model or h["conc"] == "-":
            continue
        key = h["lever"], int(h["conc"]), int(h["rep"])
        if key in points:
            raise ValueError(f"Duplicate measurement: {key}")
        data = serve(h, text)
        speed = metric(text, "Output token throughput (tok/s)")
        valid = (speed and text.rstrip().endswith("bench exit 0") and data.get("failed_reqs") == 0
                 and metric(text, "Successful requests") == int(h["n"]) == 2 * key[1]
                 and metric(text, "Total generated tokens") == int(h["n"]) * 512
                 and data.get("p50_tpot_ms") is not None)
        if valid:
            points[key] = (speed / int(h["gpus"]), data["p50_tpot_ms"])
    complete = True
    first_loss = None
    dest = root / f"{job}.csv"
    with dest.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["model", "concurrency", "status", "baseline_tok_s_gpu", "eagle3_tok_s_gpu",
                         "throughput_ratio", "baseline_p50_tpot_ms", "eagle3_p50_tpot_ms"])
        for c in (8, 32, 128, 256, 512):
            keys = [(lever, c, r) for lever in ("cudagraph", "cudagraph,spec") for r in (1, 2)]
            if not all(k in points for k in keys):
                writer.writerow([model, c, "incomplete", "", "", "", "", ""])
                complete = False
                continue
            baseline, eagle = ([points[k] for k in pair] for pair in (keys[:2], keys[2:]))
            base_speed, spec_speed = (mean(v[0] for v in arm) for arm in (baseline, eagle))
            ratio = spec_speed / base_speed
            writer.writerow([model, c, "ok", base_speed, spec_speed, ratio,
                             mean(v[1] for v in baseline), mean(v[1] for v in eagle)])
            print(f"{c} concurrent: {ratio:.3f}x baseline throughput")
            if first_loss is None and ratio <= 1:
                first_loss = c
    if complete:
        print(f"First tested concurrency with no mean throughput gain: {first_loss or 'none'}")
    return complete


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", help="spec-JOBID-aATTEMPT")
    parser.add_argument("model")
    args = parser.parse_args()
    raise SystemExit(0 if summarize(args.job, args.model) else 1)
