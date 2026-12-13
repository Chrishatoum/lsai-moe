"""Run one Slurm array point inside the project's vLLM container."""
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

POINTS = [("distinct", False), ("distinct", True), ("shared", False), ("shared", True)]
REPEATS = 2


def prompts(model, corpus, temp, workload, count, warm_count, rep):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    ids = tok(corpus.read_text(encoding="utf-8-sig"), add_special_tokens=False).input_ids
    # Use the same text suffix in paired shared/distinct cases. Sliding windows
    # allow thousands of unique requests from one book. Check token boundaries.
    length, prefix = 1024, 768
    shared = ids[:prefix]
    used = set()
    rows = []
    for start in range(1024 + rep * 17, len(ids) - length, 97):
        window = ids[start:start + length]
        tokens = shared + window[prefix:] if workload == "shared" else window
        # Both workloads use exactly the same accepted windows.
        variants = [window, shared + window[prefix:]]
        if any(tok.encode(tok.decode(v, clean_up_tokenization_spaces=False),
                          add_special_tokens=False) != v for v in variants):
            continue
        keys = (tuple(window[:16]), tuple(window[prefix:prefix + 16]))
        if any(k in used for k in keys):
            continue
        used.update(keys)
        rows.append(json.dumps({"prompt": tok.decode(tokens, clean_up_tokenization_spaces=False)}))
        if len(rows) == count + warm_count:
            break
    if len(rows) != count + warm_count:
        raise ValueError("Corpus did not yield enough distinct 1024-token prompts")
    paths = [temp / "warm.jsonl", temp / "measure.jsonl"]
    for path, subset in zip(paths, [rows[:warm_count], rows[warm_count:]]):
        path.write_text("\n".join(subset) + "\n")
    return paths


def wait_ready(server):
    deadline = time.monotonic() + 1200
    while server.poll() is None and time.monotonic() < deadline:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as reply:
                if reply.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(3)
    raise RuntimeError("Server failed readiness check; inspect server log")


def run(temp):
    model, mode = os.environ["MODEL"], os.environ["MODE"]
    index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    workload, cache = POINTS[index]
    job = os.environ["SLURM_ARRAY_JOB_ID"]
    attempt = os.environ.get("SLURM_RESTART_COUNT", "0")
    run_case(temp, model, mode, workload, cache, 4, index, job, attempt, f"prefix-{job}_{index}-a{attempt}")


def run_case(temp, model, mode, workload, cache, tp, index, job, attempt, stem, *, repeat=None, fp8_weights=None):
    smoke = mode == "smoke"
    count = 16 if smoke else 512
    out = 32 if smoke else 512
    warm_count = 4 if smoke else 256
    root = Path("results/logs")
    repeats = [repeat] if repeat is not None else range(1, (1 if smoke else REPEATS) + 1)
    for rep in repeats:
        # A fresh server prevents cached requests from leaking between repeats.
        warm, measured = prompts(model, Path(os.environ["TEXT"]), temp, workload, count, warm_count, rep)
        label = f"{stem}-r{rep}"
        with (root / (label + ".server")).open("w") as log:
            command = ["vllm", "serve", fp8_weights or model, "--tensor-parallel-size", str(tp),
                       "--max-model-len", str(1024 + out + 128),
                       "--enable-prefix-caching" if cache else "--no-enable-prefix-caching"]
            if fp8_weights:
                command += ["--tokenizer", model, "--served-model-name", model]
            server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                wait_ready(server)
                base = ["vllm", "bench", "serve", "--model", model, "--dataset-name", "custom",
                        "--skip-chat-template", "--custom-output-len", str(out), "--ignore-eos",
                        "--seed", str(rep), "--percentile-metrics", "ttft,tpot,itl",
                        "--metric-percentiles", "50,90,99"]
                with (root / (label + ".warm")).open("w") as log_warm:
                    subprocess.run(base + ["--dataset-path", str(warm), "--num-prompts", str(warm_count),
                                           "--request-rate", "inf", "--max-concurrency", str(warm_count)],
                                   stdout=log_warm, stderr=subprocess.STDOUT, check=True, timeout=600)
                warm_log = (root / (label + ".warm")).read_text(errors="replace")
                successful = re.search(r"^Successful requests:\s*(\d+)", warm_log, re.M)
                if not successful or int(successful[1]) != warm_count:
                    raise RuntimeError("Warmup incomplete; inspect warmup log")
                args = base + ["--dataset-path", str(measured), "--num-prompts", str(count),
                               "--request-rate", "inf", "--max-concurrency", str(8 if smoke else 256)]
                meta = dict(kind="serve", model=model, lever="cudagraph,prefix" if cache else "cudagraph",
                            gpus=tp, workload=workload, cache=int(cache), rate="inf", rep=rep, n=count,
                            mode=mode, point=index, batch=job, attempt=attempt, **{"in": 1024, "out": out})
                if fp8_weights:
                    meta["lever"] += ",fp8w"
                    meta["checkpoint"] = fp8_weights
                with (root / (label + ".out")).open("w") as result:
                    print("SMOKE" if smoke else "BENCH", *(f"{k}={v}" for k, v in meta.items()),
                          file=result, flush=True)
                    done = subprocess.run(args, stdout=result, stderr=subprocess.STDOUT, timeout=1200)
                    print("bench exit", done.returncode, file=result)
                    done.check_returncode()
            finally:
                try:
                    os.killpg(server.pid, signal.SIGTERM)
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()
                except ProcessLookupError:
                    pass


if __name__ == "__main__":
    run(Path(sys.argv[1]))
