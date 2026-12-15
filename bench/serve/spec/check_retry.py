"""Check each requested EAGLE-3 repeat at concurrency 512."""
import sys
from pathlib import Path

from bench.parse import header
from bench.serve.latency.report import metric


def check(job, model, repeats):
    for index in range(repeats):
        path = Path("results/logs") / f"serve-{job}_cudagraph+spec_c512_r{index + 1}.out"
        if not path.exists():  # Older sweeps numbered files in execution order.
            path = Path("results/logs") / f"serve-{job}_{index}.out"
        text = path.read_text(errors="replace")
        meta = header(text) or {}
        expected = {"model": model, "lever": "cudagraph,spec", "conc": "512", "rep": str(index + 1)}
        if (any(meta.get(k) != v for k, v in expected.items())
                or not text.rstrip().endswith("bench exit 0")
                or metric(text, "Successful requests") != 1024
                or metric(text, "Failed requests") != 0
                or metric(text, "Total generated tokens") != 524288):
            raise SystemExit(f"Incomplete repeat: {path}")
        print(f"Verified {path}")


if __name__ == "__main__":
    check(sys.argv[1], sys.argv[2], int(sys.argv[3]))
