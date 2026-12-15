"""One-node Qwen3 benchmark helpers. Run inside the vLLM 26.08 container."""
import csv
import gzip
import json
import os
from pathlib import Path

MODEL = "Qwen/Qwen3-30B-A3B"
ROOT = Path("results")


def corpus():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    return tokenizer.encode(Path(os.environ["TEXT"]).read_text(encoding="utf-8-sig"),
                            add_special_tokens=False)


def payload(tokens, output, **extra):
    return json.dumps(dict(model=MODEL, prompt=tokens, add_special_tokens=False,
                           temperature=0, max_tokens=output, ignore_eos=True, **extra),
                      separators=(",", ":")).encode()


def percentile(values, pct):
    ordered = sorted(values)
    x = (len(ordered) - 1) * pct / 100
    i = int(x)
    return round(ordered[i] + (x - i) * (ordered[min(i+1, len(ordered)-1)] - ordered[i]), 3)


def record(label, rows):
    with gzip.open(ROOT / "logs" / f"{label}.jsonl.gz", "wt", compresslevel=3) as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def read(label):
    with gzip.open(ROOT / "logs" / f"{label}.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f]


def write_csv(label, rows):
    with (ROOT / f"{label}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
