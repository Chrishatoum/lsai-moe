import glob, random, re

# Serving-side exchange per decode step, per GPU, for MoE expert parallelism over n nodes of 4 GPUs.
# vLLM (AgRsAll2AllManager): every MoE layer all-gathers all tokens' hidden vectors (BF16) on every GPU and
#   reduce-scatters the outputs, so a GPU moves 2 x 2h bytes for every token on another node: independent of top-k.
# Sparse (Megatron, DeepEP): each token goes only to its k experts, FP8 dispatch + BF16 combine = 3h bytes per
#   token-expert pair (DeepSeek-V4 rule), of which a share 1 - 1/n leaves the node: grows with k.

def bandwidth(gpus):
    bw = [float(b) * 1e9 for f in glob.glob("results/logs/a2a-*.out")
          for g, mb, b in re.findall(r"gpus=\s*(\d+) size=\s*(\d+)MB busbw=\s*([\d.]+)GB/s", open(f).read()) if int(g) == gpus and mb == "256"]
    return max(bw) if bw else 25e9

def step_bytes(kind, h, layers, k, b, nodes, gpn=4):
    # bytes per GPU per decode step that cross the network; b = running requests per engine (one token each)
    n = gpn * nodes
    per_layer = 4 * h * b * (n - gpn) if kind == "vllm" else 3 * h * k * b * (1 - 1.0 / nodes)
    return per_layer * layers

MODELS = {"Qwen3-30B-A3B": (2048, 48, 8), "Mixtral-8x7B": (4096, 32, 2), **{"g%d" % g: (2048, 16, g) for g in (1, 2, 4, 8, 16)}}

# measured: median time per token, 4 engines + EP on 1 node against 8 engines on 2 nodes at the same requests per engine
PAIRS = {"Qwen3-30B-A3B": ("4144953", "4156069"), "Mixtral-8x7B": ("4144954", "4156070")}

def tpot(job, conc, rows):
    v = [float(r["p50_tpot_ms"]) for r in rows if r["job"].split("-")[1].split("_")[0] == job and r["lever"] == "cudagraph,dp,ep" and r["conc"] == str(conc)]
    return sum(v) / len(v)

def fit_alpha():
    # extra time per step = 2 collectives x layers x alpha + bytes / B; least squares for alpha (ms per inter-node collective)
    import csv
    rows = [r for r in csv.DictReader(open("results/serve.csv")) if r["status"] == "ok"]
    pts = []
    for m, (one, two) in PAIRS.items():
        h, L, k = MODELS[m]
        for c in (128, 256, 512):
            b = c // 4
            pts.append((m, b, 2 * L, tpot(two, 2 * c, rows) - tpot(one, c, rows), 1e3 * step_bytes("vllm", h, L, k, b, 2) / bandwidth(8)))
    alpha = sum(n * (d - bw) for _, _, n, d, bw in pts) / sum(n * n for _, _, n, _, _ in pts)
    return alpha, pts

def extra_ms(kind, h, layers, k, b, nodes, alpha):
    return 2 * layers * alpha + 1e3 * step_bytes(kind, h, layers, k, b, nodes) / bandwidth(4 * nodes)

def extra_ms_ring(kind, h, layers, k, b, nodes, alpha):
    # after the 4-node miss: latency per exchange grows with the ring steps, fitted alpha is for 8 GPUs (7 steps)
    return 2 * layers * alpha * (4 * nodes - 1) / 7 + 1e3 * step_bytes(kind, h, layers, k, b, nodes) / bandwidth(4 * nodes)

def imbalance(g, per_gpu, gpus=4, trials=2000):
    # EP with uniform routing: extra load on the busiest GPU against the mean, which sets the step time
    E, k, n, tot = 8 * g, g, per_gpu * gpus, 0.0
    rnd = random.Random(0)
    for _ in range(trials):
        c = [0] * gpus
        for _ in range(n):
            for e in rnd.sample(range(E), k):
                c[e * gpus // E] += 1
        tot += max(c) / (n * k / gpus) - 1
    return 100 * tot / trials

if __name__ == "__main__":
    alpha, pts = fit_alpha()
    print("B = %.1f GB/s per GPU (2 nodes, measured all-to-all); fitted alpha = %.3f ms per inter-node collective\n" % (bandwidth(8) / 1e9, alpha))
    print("%-14s %5s %10s %10s %10s" % ("fit points", "b", "measured", "bytes only", "alpha+bytes"))
    for m, b, n, d, bw in pts:
        print("%-14s %5d %10.1f %10.1f %10.1f" % (m, b, d, bw, n * alpha + bw))
    print("\nprediction, extra ms per decode step on 2 nodes")
    print("%-14s %5s %14s %14s" % ("model", "b", "vLLM exchange", "sparse"))
    for m, (h, L, k) in MODELS.items():
        for b in (64, 128):
            print("%-14s %5d %14.1f %14.1f" % (m, b, extra_ms("vllm", h, L, k, b, 2, alpha), extra_ms("sparse", h, L, k, b, 2, alpha)))
    print("\nEP on 1 node, uniform routing: busiest GPU's extra expert load, %")
    for b in (64, 128):
        print("%5d per GPU  " % b + "  ".join("g%d %.1f" % (g, imbalance(g, b, trials=500)) for g in (1, 2, 4, 8, 16)))
