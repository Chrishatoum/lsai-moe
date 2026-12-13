import csv, os, collections

# Serving charts for docs/serving.md, drawn as plain SVG (no dependencies), same look as bench/plot.py.
OUT = "docs/img"
INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE, AQUA, GREY, RED = "#257de0", "#f47230", "#00b894", "#b9b9b9", "#ec4647"
Q, M, G = "Qwen/Qwen3-30B-A3B", "mistralai/Mixtral-8x7B-v0.1", "openai/gpt-oss-120b"
NAME = {Q: "Qwen3-30B-A3B", M: "Mixtral-8x7B", G: "gpt-oss-120b"}

R = collections.defaultdict(list)  # (job, lever, concurrency) -> rows of the repeats
for r in csv.DictReader(open("results/serve.csv")):
    if r["status"] == "ok" and r.get("conc"):
        R[r["job"].split("-")[1].split("_")[0], r["lever"], int(r["conc"])].append(r)

def mean(job, lever, conc, col="out_tok_s_gpu"):
    rs = R[job, lever, conc]
    return sum(float(r[col]) for r in rs) / len(rs)

def text(x, y, s, anchor="start", fill=INK2, size=12, weight=400):
    return '<text x="%.1f" y="%.1f" text-anchor="%s" fill="%s" font-size="%s" font-weight="%s">%s</text>' % (x, y, anchor, fill, size, weight, s)

def save(name, w, h, title, sub, body):
    os.makedirs(OUT, exist_ok=True)
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" role="img" '
           'font-family="system-ui, -apple-system, \'Segoe UI\', sans-serif"><title>%s</title>'
           '<rect x="0.5" y="0.5" width="%d" height="%d" rx="8" fill="%s" stroke="%s"/>'
           % (w, h, w, h, title, w - 1, h - 1, SURF, GRID))
    svg += text(24, 30, title, fill=INK, size=15, weight=600) + text(24, 50, sub, size=12.5) + body + "</svg>\n"
    open("%s/%s.svg" % (OUT, name), "w").write(svg)

def yaxis(x0, x1, top, bot, ymax, step, fmt="{:,}"):
    s = ""
    for t in range(0, ymax + 1, step):
        y = bot - (bot - top) * t / ymax
        s += '<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" stroke="%s"/>' % (x0, x1, y, y, AXIS if t == 0 else GRID)
        s += text(x0 - 8, y + 4, fmt.format(t), "end")
    return s

def legend(items, x=24, y=72):
    s = ""
    for label, c in items:
        s += '<rect x="%d" y="%d" width="12" height="12" rx="2" fill="%s"/>' % (x, y - 6, c) + text(x + 18, y + 4, label)
        x += 18 + len(label) * 6.7 + 22
    return s

def bars(name, title, sub, series, groups, note):
    # series: [(label, colour)]; groups: [(label, [values], text above the pair)]
    W, H, top, bot, ymax, x0, x1 = 860, 416, 116, 340, 5000, 64, 836
    ys = lambda v: bot - (bot - top) * v / ymax
    b = legend(series) + yaxis(x0, x1, top, bot, ymax, 1000)
    band = (x1 - x0) / float(len(groups))
    for i, (label, vals, above) in enumerate(groups):
        cx = x0 + band * (i + .5)
        for k, v in enumerate(vals):
            bx, by = cx - (38 * len(vals) - 14) / 2. + k * 38, ys(v)
            b += '<path d="M%.1f %d V%.1f a4 4 0 0 1 4 -4 h16 a4 4 0 0 1 4 4 V%d Z" fill="%s"/>' % (bx, bot, by + 4, bot, series[k][1])
            b += text(bx + 12, by - 6, "{:,.0f}".format(v), "middle", size=11)
        b += text(cx, ys(max(vals)) - 24, above, "middle", fill=INK, weight=600)
        b += text(cx, bot + 20, label[0], "middle", fill=INK) + text(cx, bot + 36, label[1], "middle", size=11.5)
    b += text(24, H - 12, note, size=11.5)
    save(name, W, H, title, sub, b)

def groups(jobs, a, b, above):
    g = []
    for m in (Q, M):
        for c in (32, 256):
            va, vb = mean(jobs[m], a, c), mean(jobs[m], b, c)
            g.append(((NAME[m], "%d requests at once" % c), [va, vb], above(va, vb)))
    return g

def cudagraph():
    jobs = {Q: "4083785", M: "4083786"}
    bars("serve_cudagraph", "CUDA graphs are the largest serving gain",
         "Unoptimised server against the same server with CUDA graphs, TP=4, random-token prompts",
         [("unoptimised (eager)", GREY), ("CUDA graphs", BLUE)],
         groups(jobs, "baseline", "cudagraph", lambda a, b: "%.1f×" % (b / a)),
         "Generated tokens/s per GPU, mean of 2 repeats. 1,024 tokens in, 512 out.")

def tp_ep():
    jobs = {Q: "4087619", M: "4087620"}
    bars("serve_tp_ep", "Expert parallelism never beats tensor parallelism on one node",
         "Same server with experts sliced across GPUs (TP) or placed whole on one GPU each (EP), CUDA graphs, real-text prompts",
         [("TP", BLUE), ("EP", ORANGE)],
         groups(jobs, "cudagraph", "cudagraph,ep", lambda a, b: ("EP %+.0f%%" % (100 * (b / a - 1))).replace("-", "−")),
         "Generated tokens/s per GPU, mean of 2 repeats. Qwen3 has 128 experts of width 768, Mixtral 8 of width 14,336.")

LEVERS = [("cudagraph,fp8kv", "FP8 KV cache"), ("cudagraph,ep", "EP, BF16 weights"), ("cudagraph,ep,fp8w", "EP + FP8 weights"),
          ("cudagraph,ep,int4w", "EP + INT4 weights"), ("cudagraph,chunk2048", "prefill budget 2,048"), ("cudagraph,chunk32768", "prefill budget 32,768")]

def levers(name, job, rows, title, sub="Each serving lever on its own, on top of TP=4 with CUDA graphs, real-text prompts", concs=(32, 256), reps=2, hi=10):
    W, rh, y0, x00, pw, lo, n = 860, 30, 132, 190, 290, -40, len(rows)
    b = legend([("faster", BLUE), ("slower", RED), ("within ±3%, the run-to-run noise", GREY)])
    for p, c in enumerate(concs):
        x0 = x00 + p * (pw + 50)
        xs = lambda d: x0 + pw * (d - lo) / float(hi - lo)
        b += text(x0, y0 - 22, "%d requests at once" % c, fill=INK, size=13, weight=600)
        for t in range(lo, hi + 1, 10):
            b += '<line x1="%.1f" x2="%.1f" y1="%d" y2="%d" stroke="%s"/>' % (xs(t), xs(t), y0 - 8, y0 + n * rh, AXIS if t == 0 else GRID)
            b += text(xs(t), y0 + n * rh + 16, ("%+d%%" % t).replace("-", "−") if t else "0", "middle", size=11)
        ref = mean(job, "cudagraph", c)
        for j, (lv, label) in enumerate(rows):
            y, d = y0 + j * rh, 100 * (mean(job, lv, c) / ref - 1)
            if p == 0:
                b += text(x00 - 16, y + 16, label, "end", fill=INK)
            col = GREY if abs(d) < 3 else BLUE if d > 0 else RED
            w, r = abs(xs(d) - xs(0)), min(4, abs(xs(d) - xs(0)))
            if d > 0:
                b += '<path d="M%.1f %d h%.1f a%.1f %.1f 0 0 1 %.1f %.1f v%.1f a%.1f %.1f 0 0 1 -%.1f %.1f h-%.1f Z" fill="%s"/>' % (
                    xs(0), y + 4, w - r, r, r, r, r, 16 - 2 * r, r, r, r, r, w - r, col)
            else:
                b += '<path d="M%.1f %d h-%.1f a%.1f %.1f 0 0 0 -%.1f %.1f v%.1f a%.1f %.1f 0 0 0 %.1f %.1f h%.1f Z" fill="%s"/>' % (
                    xs(0), y + 4, w - r, r, r, r, r, 16 - 2 * r, r, r, r, r, w - r, col)
            b += text(xs(d) + (6 if d > 0 else -6), y + 16, ("%+.0f%%" % d).replace("-", "−"), "start" if d > 0 else "end", fill=INK, size=11.5, weight=600)
    H = y0 + n * rh + 52
    b += text(24, H - 12, "Change in generated tokens/s per GPU against TP + CUDA graphs in the same job ({:,.0f} and {:,.0f}). Mean of {} repeats.".format(
        mean(job, "cudagraph", concs[0]), mean(job, "cudagraph", concs[1]), reps), size=11.5)
    save(name, W, H, title, sub, b)

def best():
    jobs = {Q: "4101746", M: "4101748"}
    bars("serve_best", "Optimised serving is 1.6× to 7.3× the unoptimised server",
         "Unoptimised server against CUDA graphs + FP8 KV cache + prefill budget 32,768, TP=4, real-text prompts",
         [("unoptimised (eager)", GREY), ("optimised", BLUE)],
         groups(jobs, "baseline", "cudagraph,fp8kv,chunk32768", lambda a, b: "%.1f×" % (b / a)),
         "Generated tokens/s per GPU, mean of 2 repeats, both servers in the same job. 1,024 tokens in, 512 out.")

def peak():
    g = []
    for m, job in ((Q, "4108481"), (M, "4108485")):
        for c in (256, 512):
            a, b = mean(job, "cudagraph", c), mean(job, "cudagraph,fp8kv", c)
            g.append(((NAME[m], "%d requests at once" % c), [a, b], "%+.0f%%" % (100 * (b / a - 1))))
    bars("serve_peak", "The FP8 KV cache adds 3–4% at both loads: peaks of 4,484 (Qwen3) and 2,843 (Mixtral)",
         "TP=4 with CUDA graphs, with and without the FP8 KV cache, real-text prompts",
         [("CUDA graphs", BLUE), ("CUDA graphs + FP8 KV cache", ORANGE)], g,
         "Generated tokens/s per GPU, mean of 3 repeats. The FP8 KV cache is ahead in every repeat, on both models at both loads.")

def peak_ratio():
    g = []
    for m, base, top in ((Q, "4113255", "4108481"), (M, "4113256", "4108485")):
        a, b = mean(base, "baseline", 512), mean(top, "cudagraph,fp8kv", 512)
        g.append(((NAME[m], "512 requests at once"), [a, b], "%.1f×" % (b / a)))
    bars("serve_peak_ratio", "At the peak load the best setting is 1.9× the unoptimised server for Qwen3, 1.2× for Mixtral",
         "Unoptimised server (eager, TP=4) against CUDA graphs + FP8 KV cache, both at 512 requests at once, real-text prompts",
         [("unoptimised (eager)", GREY), ("CUDA graphs + FP8 KV cache", BLUE)], g,
         "Generated tokens/s per GPU. Unoptimised: mean of 2 repeats (jobs 4113255, 4113256); best: mean of 3 (4108481, 4108485).")

def gptoss():
    job, g = "4113254", []
    for c in (256, 512):
        a, b = mean(job, "baseline", c), mean(job, "cudagraph", c)
        g.append(((NAME[G], "%d requests at once" % c), [a, b], "%.1f×" % (b / a)))
    bars("serve_gptoss", "gpt-oss-120b: CUDA graphs give 2.9× at 256 requests at once and 2.0× at 512",
         "Unoptimised server against the same server with CUDA graphs, TP=4, MXFP4 weights, real-text prompts",
         [("unoptimised (eager)", GREY), ("CUDA graphs", BLUE)], g,
         "Generated tokens/s per GPU, mean of 3 repeats (job 4113254). Repeats are within 10% of each other.")

def cg1024():
    g = []
    for m, job in ((Q, "4115844"), (M, "4115845")):
        for c in (512, 1024):
            v = [mean(job, l, c) for l in ("cudagraph", "cudagraph,cg1024", "cudagraph,cg1024,fp8kv")]
            g.append(((NAME[m], "{:,} requests at once".format(c)), v, ("%+.0f%%" % (100 * (v[1] / v[0] - 1))).replace("-", "−")))
    bars("serve_cg1024", "Graphs up to batch 1,024 recover the drop at 1,024 requests on Qwen3 (+23%), little on Mixtral (+3%)",
         "TP=4 with CUDA graphs captured up to batch 512 (default) or 1,024, real-text prompts; above each group: 1,024 against 512",
         [("graphs up to 512 (default)", BLUE), ("graphs up to 1,024", ORANGE), ("graphs up to 1,024 + FP8 KV cache", AQUA)], g,
         "Generated tokens/s per GPU, mean of 3 repeats; Qwen3 in job 4115844, Mixtral in job 4115845.")

def batching():
    W, H, top, bot, pw = 860, 416, 116, 340, 330
    jobs, CONCS = [(Q, "4088845", BLUE), (M, "4092025", ORANGE), (G, "4108483", AQUA)], [32, 64, 128, 256, 512, 1024]
    b = ""
    for i, (m, _, c) in enumerate(jobs):
        x = 24 + i * 150
        b += '<line x1="%d" x2="%d" y1="72" y2="72" stroke="%s" stroke-width="2" stroke-linecap="round"/>' % (x, x + 16, c)
        b += '<circle cx="%d" cy="72" r="4" fill="%s" stroke="%s" stroke-width="2"/>' % (x + 8, c, SURF) + text(x + 22, 76, NAME[m])
    panels = [("Generated tokens/s per GPU", "out_tok_s_gpu", 5000, 1000, "{:,}"), ("Median time per token, ms", "p50_tpot_ms", 100, 20, "{}")]
    for p, (label, col, ymax, step, fmt) in enumerate(panels):
        x0 = 64 + p * (pw + 76)
        xs = lambda c: x0 + 20 + CONCS.index(c) * (pw - 40) / 5.0
        ys = lambda v: bot - (bot - top) * v / ymax
        b += text(x0, top - 14, label, fill=INK, size=13, weight=600) + yaxis(x0, x0 + pw, top, bot, ymax, step, fmt)
        for c in CONCS:
            b += text(xs(c), bot + 20, "{:,}".format(c), "middle")
        b += text(x0 + pw / 2, bot + 38, "requests at once", "middle", size=11.5)
        for m, job, colr in jobs:
            pts = [(xs(c), ys(mean(job, "cudagraph", c, col))) for c in CONCS]
            b += '<polyline fill="none" stroke="%s" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="%s"/>' % (
                colr, " ".join("%.1f,%.1f" % q for q in pts))
            for q in pts:
                b += '<circle cx="%.1f" cy="%.1f" r="4" fill="%s" stroke="%s" stroke-width="2"/>' % (q[0], q[1], colr, SURF)
            v = mean(job, "cudagraph", 1024, col)
            b += text(pts[-1][0] + 10, pts[-1][1] + 4, "{:,.0f}".format(v), fill=INK, size=11.5, weight=600)
    b += text(24, H - 12, "TP=4, CUDA graphs, real-text prompts, mean of 2 repeats. The two Qwen3 repeats at 512 differ by 15% (4,498 and 3,866).", size=11.5)
    save("serve_batching", W, H, "Throughput levels off by 512 requests at once on all three models",
         "Throughput and time per token as the number of concurrent requests doubles", b)

def nodes():
    g = []
    for m, one, two in ((Q, "4144953", "4156069"), (M, "4144954", "4156070")):
        for c in (128, 256, 512):
            a, b = mean(one, "cudagraph,dp,ep", c), mean(two, "cudagraph,dp,ep", 2 * c)
            g.append(((NAME[m], "%d per engine" % (c // 4)), [a, b], ("%+.0f%%" % (100 * (b / a - 1))).replace("-", "\u2212")))
    bars("serve_nodes", "EP over two nodes: Qwen3 loses 53\u201360%, Mixtral 31\u201345% against one node",
         "One engine per GPU with EP, same requests per engine; vLLM's all-to-all (all-gather + reduce-scatter) over Slingshot",
         [("1 node, 4 GPUs", BLUE), ("2 nodes, 8 GPUs", ORANGE)], g,
         "Generated tokens/s per GPU, real-text prompts, mean of 3 repeats. Jobs 4144953/4144954 (1 node) and 4156069/4156070 (2 nodes).")

cudagraph(); tp_ep(); batching(); best(); peak(); peak_ratio(); gptoss(); cg1024(); nodes()
levers("serve_levers", "4088844", LEVERS, "Qwen3-30B-A3B: only the FP8 KV cache beats the reference at high load")
levers("serve_levers_mixtral", "4092024", [LEVERS[0]] + LEVERS[4:], "Mixtral-8x7B: no setting beats the reference by more than the noise")
levers("serve_attn", "4108474", [("cudagraph,attnflashinfer", "FlashInfer"), ("cudagraph,attntriton_attn", "Triton")],
       "Qwen3-30B-A3B: the default attention kernel (FlashAttention) is the fastest",
       "Other attention kernels against the default, TP=4 with CUDA graphs, real-text prompts")
levers("serve_attn_mixtral", "4108475", [("cudagraph,attnflashinfer", "FlashInfer"), ("cudagraph,attntriton_attn", "Triton")],
       "Mixtral-8x7B: no attention kernel beats the default (FlashAttention)",
       "Other attention kernels against the default, TP=4 with CUDA graphs, real-text prompts")
levers("serve_eplb", "4113371", [("cudagraph,ep", "EP"), ("cudagraph,ep,rr", "EP, round-robin flag"), ("cudagraph,ep,ebal", "EP, balance logged"), ("cudagraph,ep,eplb", "EP + EPLB")],
       "Qwen3-30B-A3B: vLLM's expert load balancing makes EP slower, not faster",
       "EP settings against TP, all with CUDA graphs, real-text prompts; EPLB moves experts every 500 steps")
levers("serve_eplb_mixtral", "4113372", [("cudagraph,ep", "EP"), ("cudagraph,ep,rr", "EP, round-robin flag"), ("cudagraph,ep,ebal", "EP, balance logged"), ("cudagraph,ep,eplb", "EP + EPLB")],
       "Mixtral-8x7B: EP costs 16% at high load and EPLB does not win it back",
       "EP settings against TP, all with CUDA graphs, real-text prompts; EPLB moves experts every 500 steps")
levers("serve_long", "4113447", [("cudagraph,fp8kv", "FP8 KV cache"), ("cudagraph,chunk32768", "Prefill budget 32,768")],
       "Qwen3-30B-A3B, 16,384-token prompts: the FP8 KV cache gains 11% at high load",
       "Each lever on its own, on top of TP=4 with CUDA graphs, 16,384 tokens in, 512 out, real-text prompts")
levers("serve_uniform", "4115846", [("cudagraph,uniform", "TP, uniform routing"), ("cudagraph,ep", "EP"), ("cudagraph,ep,uniform", "EP, uniform routing"),
       ("cudagraph,dp", "4 copies, one per GPU"), ("cudagraph,dp,ep", "4 engines + EP (all-to-all)")],
       "Qwen3-30B-A3B: with uniform routing EP still trails TP (3,456 against 3,608 at 256, −4%)",
       "Against TP with CUDA graphs; uniform routing replaces the router with random experts (text is meaningless, cost is not)")
levers("serve_uniform_mixtral", "4115847", [("cudagraph,uniform", "TP, uniform routing"), ("cudagraph,ep", "EP"), ("cudagraph,ep,uniform", "EP, uniform routing"),
       ("cudagraph,dp,ep", "4 engines + EP (all-to-all)")],
       "Mixtral-8x7B: uniform routing changes nothing, so uneven load explains none of EP's loss",
       "Against TP with CUDA graphs; uniform routing replaces the router with random experts (text is meaningless, cost is not)")
levers("serve_fp8tp", "4115850", [("cudagraph,fp8tp", "FP8 weights, TP (our plugin)"), ("cudagraph,fp8tp,fp8kv", "FP8 weights, TP + FP8 KV cache"),
       ("cudagraph,ep,fp8w", "FP8 weights, EP")],
       "Qwen3-30B-A3B: FP8 weights now load under TP=4, but run 13–15% slower than BF16",
       "Against BF16 TP with CUDA graphs, real-text prompts; FP8 under TP uses the Triton kernel with 64x64 blocks", (256, 512), 3)
levers("serve_long_mixtral", "4139688", [("cudagraph,fp8kv", "FP8 KV cache"), ("cudagraph,chunk32768", "Prefill budget 32,768")],
       "Mixtral-8x7B, 16,384-token prompts: the FP8 KV cache gains 6% and cuts the first-token wait from 63 s to 5 s",
       "Each lever on its own, on top of TP=4 with CUDA graphs, 16,384 tokens in, 512 out, real-text prompts")
levers("serve_place", "4143538", [("cudagraph,ep", "EP, vLLM's placement"), ("cudagraph,ep,placerr", "EP, round robin"),
       ("cudagraph,ep,placegreedy", "EP, load-aware placement")],
       "Qwen3-30B-A3B: load-aware placement recovers 2–4 points of EP's loss, TP still wins",
       "Against TP with CUDA graphs, real-text prompts; placement map fitted offline on another job's expert load", (32, 256), 3)
levers("serve_moecfg", "4143611", [("cudagraph,moecfgh200", "H200 kernel settings"), ("cudagraph,fp8kv,moecfgh200", "H200 settings + FP8 KV cache")],
       "Qwen3-30B-A3B: vLLM's H200 MoE kernel settings do not help on the GH200",
       "Against TP with CUDA graphs and vLLM's fallback MoE kernel settings, real-text prompts", (256, 512), 3)
levers("serve_moecfg_mixtral", "4143612", [("cudagraph,moecfgh200", "H200 kernel settings"), ("cudagraph,fp8kv,moecfgh200", "H200 settings + FP8 KV cache")],
       "Mixtral-8x7B: vLLM's H200 MoE kernel settings gain 5% at 512 requests at once",
       "Against TP with CUDA graphs and vLLM's fallback MoE kernel settings, real-text prompts", (256, 512), 3)
levers("serve_tuned", "4171837", [("cudagraph,moecfgh200", "H200 settings"), ("cudagraph,moecfggh200", "GH200-tuned settings"),
       ("cudagraph,ep", "EP"), ("cudagraph,ep,moecfggh200", "EP, GH200-tuned settings")],
       "Qwen3-30B-A3B: our GH200-tuned MoE kernel settings are slower than vLLM's fallback",
       "Against TP with CUDA graphs and vLLM's fallback MoE kernel settings, real-text prompts", (256, 512), 3)
levers("serve_tuned_mixtral", "4171841", [("cudagraph,moecfgh200", "H200 settings"), ("cudagraph,moecfggh200", "GH200-tuned settings"),
       ("cudagraph,ep", "EP")],
       "Mixtral-8x7B: the H200 settings gain 6%, our GH200-tuned ones lose 10% at 256",
       "Against TP with CUDA graphs and vLLM's fallback MoE kernel settings, real-text prompts", (256, 512), 3)
levers("serve_235b", "4171842", [("cudagraph,fp8kv", "FP8 KV cache"), ("cudagraph,fp8kv,moecfgh200", "FP8 KV cache + H200 settings"),
       ("cudagraph,ep", "EP")],
       "Qwen3-235B-A22B (FP8): the FP8 KV cache gains 24% at 512 requests at once",
       "Each lever against TP=4 with CUDA graphs (vLLM's defaults), real-text prompts", (256, 512), 2, 30)
levers("serve_gptoss_levers", "4113254", [("cudagraph,ep", "EP"), ("cudagraph,fp8kv", "FP8 KV cache")],
       "gpt-oss-120b: neither EP nor the FP8 KV cache helps",
       "Each lever on its own, on top of TP=4 with CUDA graphs, MXFP4 weights, real-text prompts", (256, 512), 3)
print("wrote %s/serve_*.svg" % OUT)
