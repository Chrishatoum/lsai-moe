# Tune vLLM's Triton MoE kernel settings on this GPU, resumable after preemption.
# python3 bench/serve/tune_moe.py OUT E N H TOPK   (N = expert width per GPU; needs BM = path to vLLM's benchmark_moe.py)
# Times every setting of vLLM's search space at every batch size with vLLM's own benchmark_config; the settings are
# split over the GPUs and each GPU appends one line per setting to OUT/E=..,N=.._r<gpu>.jsonl, so a restart skips them.
# When all are done it writes the fastest per batch size to results/moe_configs/gh200/ in vLLM's file format.
import json, os, subprocess, sys

OUT, E, N, H, K = sys.argv[1], *map(int, sys.argv[2:6])
SMOKE = os.environ.get("SMOKE")
MS = [64, 256] if SMOKE else [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 1536, 2048, 3072, 4096]
NAME = "E=%d,N=%d" % (E, N)
RANK = os.environ.get("TUNE_RANK")


def lines(path):  # a preempted job can leave a cut-off last line
    for l in open(path) if os.path.exists(path) else ():
        try:
            yield json.loads(l)
        except ValueError:
            pass


def tune(rank, world):
    import torch
    sys.path.insert(0, os.path.dirname(os.environ["BM"]))
    try:
        import ray  # benchmark_moe imports ray at the top but we do not use it
    except ImportError:
        import types
        for m in ("ray", "ray.experimental", "ray.experimental.tqdm_ray"):
            sys.modules[m] = types.ModuleType(m)
        sys.modules["ray"].remote = lambda *a, **k: (lambda c: c)
        sys.modules["ray.experimental.tqdm_ray"].tqdm = lambda x: x
    from benchmark_moe import benchmark_config, clear_triton_cache, get_configs_compute_bound
    torch.set_default_device("cuda")
    space = get_configs_compute_bound(True, None)[rank::world][:4 if SMOKE else None]
    path = "%s/%s_r%d.jsonl" % (OUT, NAME, rank)
    seen = {json.dumps(r["config"], sort_keys=True) for r in lines(path)}
    with open(path, "a") as f:
        for i, c in enumerate(space):
            if json.dumps(c, sort_keys=True) in seen:
                continue
            us = {}
            for m in MS:
                try:
                    us[m] = benchmark_config(c, m, E, 2 * N, H, K, torch.bfloat16, False, False, num_iters=20)
                except Exception as e:  # settings that do not fit in shared memory fail at every batch size
                    us = {"error": "%s: %s" % (type(e).__name__, str(e)[:200])}
                    break
            f.write(json.dumps({"config": c, "us": us}) + "\n")
            f.flush()
            if i % 50 == 49:
                clear_triton_cache()


def merge():
    rows = [r for f in sorted(os.listdir(OUT)) if f.startswith(NAME + "_r") for r in lines(os.path.join(OUT, f))]
    ok = [r for r in rows if "error" not in r["us"]]
    print("%s: %d settings timed, %d failed" % (NAME, len(ok), len(rows) - len(ok)))
    best = {m: min(ok, key=lambda r: r["us"][str(m)]) for m in MS}
    for m in MS:
        print("  M=%-5d %8.1f us  %s" % (m, best[m]["us"][str(m)], best[m]["config"]))
    d = OUT if SMOKE else "results/moe_configs/gh200"
    os.makedirs(d, exist_ok=True)
    with open("%s/%s,device_name=NVIDIA_GH200_120GB.json" % (d, NAME), "w") as f:
        json.dump({str(m): best[m]["config"] for m in MS}, f, indent=4)
        f.write("\n")


if RANK is not None:
    tune(int(RANK), 4)
else:
    os.makedirs(OUT, exist_ok=True)
    cache = os.environ.get("TRITON_CACHE_DIR", "/tmp/triton")
    procs = [subprocess.Popen([sys.executable] + sys.argv, env=dict(os.environ, TUNE_RANK=str(g), CUDA_VISIBLE_DEVICES=str(g),
                                                                      TRITON_CACHE_DIR="%s/%d" % (cache, g))) for g in range(4)]
    if any(p.wait() for p in procs):
        sys.exit("a tuning process failed")
    merge()
