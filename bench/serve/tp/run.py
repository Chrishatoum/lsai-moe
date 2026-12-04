"""Measure one copy on one or two GPUs using the part 1 control workload."""
import os
import sys
from pathlib import Path

from bench.serve.prefix.run import run_case

MODELS = {"qwen": ("Qwen/Qwen3-30B-A3B", "4091735"), "mixtral": ("mistralai/Mixtral-8x7B-v0.1", "4091842")}


if __name__ == "__main__":
    temp, name, degree = sys.argv[1:]
    tp = int(degree)
    if tp not in (1, 2):
        raise ValueError("Expected TP1 or TP2")
    job = os.environ["SLURM_JOB_ID"]
    attempt = os.environ.get("SLURM_RESTART_COUNT", "0")
    stem = f"tp-{job}-a{attempt}-{name}-{tp}"
    run_case(Path(temp), MODELS[name][0], "full", "distinct", False, tp, tp, job, attempt, stem)
