"""One finite-arrival-rate sweep against an already running vLLM server."""
import os
import subprocess
import sys
from pathlib import Path

from bench.serve.prefix.run import prompts
from bench.serve.latency.report import RATES, COUNT, TTFT, TPOT, MIN_FRACTION, metric


def main(temp):
    model, job = os.environ["MODEL"], os.environ["SLURM_JOB_ID"]
    stem = Path("results/logs") / f"latency-{job}-a{os.environ.get('SLURM_RESTART_COUNT', '0')}"
    for rep, rates in enumerate((RATES, reversed(RATES)), 1):
        warm, measured = prompts(model, Path(os.environ["TEXT"]), temp, "distinct", COUNT, 32, rep)
        base = ["vllm", "bench", "serve", "--model", model, "--dataset-name", "custom",
                "--skip-chat-template", "--custom-output-len", "512", "--ignore-eos", "--seed", str(rep),
                "--percentile-metrics", "ttft,tpot,itl", "--metric-percentiles", "50,90,99"]
        warm_log = Path(f"{stem}-r{rep}.warm")
        with warm_log.open("w") as log:
            subprocess.run(base + ["--dataset-path", str(warm), "--num-prompts", "32", "--request-rate", "inf"],
                           stdout=log, stderr=subprocess.STDOUT, timeout=600, check=True)
        if metric(warm_log.read_text(), "Successful requests") != 32:
            raise RuntimeError(f"Incomplete warmup: {warm_log}")
        for rate in rates:
            path = Path(f"{stem}-{rate}-r{rep}.out")
            with path.open("w") as log:
                print(f"BENCH kind=serve model={model} lever=cudagraph gpus=4 in=1024 out=512 n={COUNT} "
                      f"rate={rate} rep={rep} data=text workload=latency ttft_target_ms={TTFT} "
                      f"tpot_target_ms={TPOT} min_rate_fraction={MIN_FRACTION}", file=log, flush=True)
                result = subprocess.run(base + ["--dataset-path", str(measured), "--num-prompts", str(COUNT),
                                                "--request-rate", str(rate)], stdout=log,
                                        stderr=subprocess.STDOUT, timeout=1200)
                print("bench exit", result.returncode, file=log)
                result.check_returncode()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
