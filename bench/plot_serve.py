import csv, os, collections, math, sys

sys.path.insert(0, "theory")
import serve_comm

# Serving charts for docs/serving.md, plain SVG, no dependencies. Missing points are drawn as dashed TBD placeholders,
# so rerunning `python3 bench/plot_serve.py` after `bench/parse.py` fills them in.
OUT = "docs/img"
INK, INK2, INK3, GRID, AXIS, SURF = "#191919", "#5c5c5c", "#8a8a8a", "#ececec", "#c2c2c2", "#ffffff"
BLUE, LBLUE, ORANGE, AQUA, GREY, RED = "#257de0", "#94bff0", "#f47230", "#00b894", "#b9b9b9", "#ec4647"
Q, M, G, B = "Qwen/Qwen3-30B-A3B", "mistralai/Mixtral-8x7B-v0.1", "openai/gpt-oss-120b", "Qwen/Qwen3-235B-A22B-FP8"
NAME = {Q: "Qwen3-30B-A3B", M: "Mixtral-8x7B", G: "gpt-oss-120b", B: "Qwen3-235B-A22B"}
MINUS = "−"

R = collections.defaultdict(list)  # (job, lever, concurrency) -> rows of the repeats
RG = collections.defaultdict(list)
for r in csv.DictReader(open("results/serve.csv")):
    if r["status"] == "ok" and r.get("conc"):
        R[r["job"].split("-")[1].split("_")[0], r["lever"], int(r["conc"])].append(r)
        RG[r["model"], r["lever"], int(r.get("nodes") or 1), int(r["conc"])].append(r)  # by model, for the g1..g16 sweep

def vals(job, lever, conc, col="out_tok_s_gpu"):
    return [float(r[col]) for r in R[job, lever, conc]]

def mean(job, lever, conc, col="out_tok_s_gpu"):
    v = vals(job, lever, conc, col)
    return sum(v) / len(v) if v else None

def pt(job, lever, conc):
    v = vals(job, lever, conc)
    return (sum(v) / len(v), v) if v else None

def pct(d):
    return "0%" if round(d) == 0 else ("%+.0f%%" % d).replace("-", MINUS)

def ratio(a, b):
    return "%.1f×" % (b[0] / a[0]) if a and b else "TBD"

def change(a, b):
    return pct(100 * (b[0] / a[0] - 1)) if a and b else "TBD"

def num(v):
    return "{:,.0f}".format(v)

def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def text(x, y, s, anchor="start", fill=INK2, size=12, weight=400, extra=""):
    return '<text x="%.1f" y="%.1f" text-anchor="%s" fill="%s" font-size="%s" font-weight="%s"%s>%s</text>' % (
        x, y, anchor, fill, size, weight, extra, esc(s))

def tip(s):
    return "<title>%s</title>" % esc(s)

def wrap(s, n):
    lines, cur = [], ""
    for w in s.split():
        if cur and len(cur) + len(w) + 1 > n:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + [cur]

def save(name, w, h, title, sub, body, note=""):
    notes = wrap(note, int(w / 6.4)) if note else []
    h += 16 * max(0, len(notes) - 1)
    os.makedirs(OUT, exist_ok=True)
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" role="img" '
           'font-family="system-ui, -apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif"><title>%s</title>'
           '<rect x="0.5" y="0.5" width="%d" height="%d" rx="10" fill="%s" stroke="%s"/>'
           % (w, h, w, h, esc(title), w - 1, h - 1, SURF, AXIS))
    svg += text(28, 36, title, fill=INK, size=16.5, weight=650) + text(28, 58, sub, size=12.5) + body
    for i, l in enumerate(notes):
        svg += text(28, h - 16 - 16 * (len(notes) - 1 - i), l, fill=INK3, size=11.5)
    open("%s/%s.svg" % (OUT, name), "w").write(svg + "</svg>\n")

def nice(v):
    m = 10 ** math.floor(math.log10(v))
    for s in (1, 2, 2.5, 5, 10):
        if v / (s * m) <= 1:
            return s * m

def yaxis(x0, x1, top, bot, ymax, step, fmt="{:,.0f}"):
    s, t = "", 0
    while t <= ymax + 1e-9:
        y = bot - (bot - top) * t / ymax
        s += '<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" stroke="%s"/>' % (x0, x1, y, y, AXIS if t == 0 else GRID)
        s += text(x0 - 8, y + 4, fmt.format(t), "end", fill=INK3, size=11.5)
        t += step
    return s

def legend(items, x=28, y=86):
    s = ""
    for label, c in items:
        s += '<rect x="%d" y="%d" width="12" height="12" rx="3" fill="%s" stroke="%s"%s/>' % (
            x, y - 7, c or SURF, c or INK3, "" if c else ' stroke-dasharray="3 2"')
        s += text(x + 18, y + 3.5, label, size=12)
        x += 18 + len(label) * 6.6 + 26
    return s

def bar(x, w, top, bot, fill, label):
    r = min(4, (bot - top) / 2)
    return '<path d="M%.1f %.1f V%.1f a%.1f %.1f 0 0 1 %.1f -%.1f h%.1f a%.1f %.1f 0 0 1 %.1f %.1f V%.1f Z" fill="%s">%s</path>' % (
        x, bot, top + r, r, r, r, r, w - 2 * r, r, r, r, r, bot, fill, tip(label))

def whisker(c, a, b, horiz=False):
    # thin range line from a to b with end caps, at centre c (x for vertical bars, y for horizontal ones)
    if abs(b - a) < 1.5:
        return ""
    d = "M%.1f %.1f H%.1f M%.1f %.1f v6 M%.1f %.1f v6" % (a, c, b, a, c - 3, b, c - 3) if horiz else \
        "M%.1f %.1f V%.1f M%.1f %.1f h6 M%.1f %.1f h6" % (c, a, b, c - 3, a, c - 3, b)
    return '<path d="%s" stroke="%s" stroke-width="1.4" fill="none" opacity=".7"/>' % (d, INK)

def bars(name, title, sub, series, groups, note, W=880):
    # series: [(label, colour)]; groups: [((label, sublabel), [(mean, repeats) or None], text above the group)]
    H, top, bot, x0, x1 = 440, 132, 352, 72, W - 28
    peak = max(max(v[1]) for _, vs, _ in groups for v in vs if v)
    step = nice(peak / 6.0)
    ymax = step * math.ceil(peak * 1.1 / step)
    ys = lambda v: bot - (bot - top) * v / ymax
    b = legend(series + ([("TBD, run pending", None)] if any(v is None for _, vs, _ in groups for v in vs) else []))
    b += yaxis(x0, x1, top, bot, ymax, step)
    band, bw, gap = (x1 - x0) / float(len(groups)), 30, 4
    for i, ((l1, l2), vs, above) in enumerate(groups):
        cx, tops = x0 + band * (i + .5), [bot - 52]
        for k, v in enumerate(vs):
            bx = cx - (len(vs) * bw + (len(vs) - 1) * gap) / 2. + k * (bw + gap)
            if v is None:
                b += '<rect x="%.1f" y="%.1f" width="%d" height="46" rx="4" fill="none" stroke="%s" stroke-dasharray="4 3"/>' % (bx, bot - 46, bw, INK3)
                b += text(bx + bw / 2, bot - 18, "TBD", "middle", fill=INK3, size=10, weight=650)
                continue
            m, reps = v
            b += bar(bx, bw, ys(m), bot, series[k][1], "%s, %s, %s: %s tokens/s per GPU (repeats %s)" % (
                l1, l2, series[k][0], num(m), ", ".join(num(r) for r in reps)))
            if len(reps) > 1:
                b += whisker(bx + bw / 2, ys(min(reps)), ys(max(reps)))
            tops.append(min(ys(m), ys(max(reps))) - 7)
            b += text(bx + bw / 2, tops[-1], num(m), "middle", size=10.5)
        if above:
            b += text(cx, min(tops) - 20, above, "middle", fill=INK, size=13.5, weight=650)
        b += text(cx, bot + 21, l1, "middle", fill=INK, size=12.5, weight=600)
        for k, l in enumerate(l2.split("\n")):
            b += text(cx, bot + 38 + 15 * k, l, "middle", fill=INK3, size=11.5)
    save(name, W, H + 15 * max(l2.count("\n") for (_, l2), _, _ in groups), title, sub, b, note)

def groups(jobs, a, b, above, concs=(32, 256)):
    return [((NAME[m], "%d requests at once" % c), [pt(jobs[m], a, c), pt(jobs[m], b, c)], above(pt(jobs[m], a, c), pt(jobs[m], b, c)))
            for m in (Q, M) for c in concs]

# ---------- overview ----------

def headline():
    rows = [(Q, "4156079", 512, "cudagraph,dp,fp8kv", "DP attention + FP8 KV cache"), (M, "4156080", 1024, "cudagraph,cg1024,fp8kv,moecfgh200", "graphs to 1,024 + FP8 KV + H200 MoE settings"),
            (G, "4113254", 512, "cudagraph", "vLLM defaults"), (B, "4171842", 512, ("4173483", "cudagraph,dp,fp8kv"), "DP attention + FP8 KV cache")]
    g = []
    for m, job, c, best, how in rows:
        v = [pt(job, "baseline", c), pt(job, "cudagraph", c), pt(*best, c) if isinstance(best, tuple) else pt(job, best, c)]
        g.append(((NAME[m], "{:,} requests at once\n{}".format(c, how)), v, ratio(v[0], v[2])))
    bars("serve_headline", "Best serving throughput per model on one GH200 node, against the unoptimised server",
         "Generated tokens/s per GPU at each model's peak load, the three servers of a model in the same job (Qwen3-235B's best in its own); above: best against unoptimised",
         [("unoptimised (eager, TP=4)", GREY), ("vLLM defaults (CUDA graphs, TP=4)", LBLUE), ("our best setting", BLUE)], g,
         "Bars are means, whiskers the range of the repeats (3 per point, 2 for Qwen3-235B). Jobs 4156079, 4156080, 4113254, 4171842 and 4173483. "
         "gpt-oss-120b's best is vLLM's default: no lever beat it. Real-text prompts, 1,024 tokens in, 512 out.", W=1060)

def matrix():
    same = lambda job, lever, conc, ref="cudagraph": (job, lever, conc, job, ref, conc)
    cg = lambda j, c: (j, "cudagraph", c, j, "baseline", c)
    noq = "no released checkpoint in that precision"
    rows = [
        ("Turned on first", "CUDA graphs (against eager)", {Q: cg("4156079", 512), M: cg("4156080", 512), G: cg("4113254", 512), B: cg("4171842", 512)}),
        ("Load and memory", "FP8 KV cache", {Q: same("4108481", "cudagraph,fp8kv", 512), M: same("4108485", "cudagraph,fp8kv", 512),
                                             G: same("4113254", "cudagraph,fp8kv", 512), B: same("4171842", "cudagraph,fp8kv", 512)}),
        ("", "FP8 KV cache, 16k-token prompts", {Q: same("4113447", "cudagraph,fp8kv", 256), M: same("4139688", "cudagraph,fp8kv", 256)}),
        ("", "CUDA graphs up to batch 1,024", {Q: same("4115844", "cudagraph,cg1024", 1024), M: same("4115845", "cudagraph,cg1024", 1024),
                                               G: "vLLM already captures up to 1,024 for this model"}),
        ("Where the experts live", "EP instead of TP", {Q: same("4171837", "cudagraph,ep", 512), M: same("4171841", "cudagraph,ep", 512),
                                                        G: same("4113254", "cudagraph,ep", 512), B: same("4171842", "cudagraph,ep", 512)}),
        ("", "EP + load-aware placement (ours)", {Q: same("4143538", "cudagraph,ep,placegreedy", 256), M: "not run: uniform routing showed nothing to gain"}),
        ("", "EP + vLLM's EPLB", {Q: same("4113371", "cudagraph,ep,eplb", 256), M: same("4113372", "cudagraph,ep,eplb", 256)}),
        ("", "DP attention, experts sliced", {Q: same("4144953", "cudagraph,dp", 512), M: same("4174778", "cudagraph,dp", 1024),
                                                 B: same("4173483", "cudagraph,dp,fp8kv", 512, "cudagraph,fp8kv")}),
        ("", "DP attention + EP", {Q: same("4144953", "cudagraph,dp,ep", 512), M: same("4144954", "cudagraph,dp,ep", 512)}),
        ("", "DP attention + EP over 2 nodes", {Q: ("4156069", "cudagraph,dp,ep", 1024, "4144953", "cudagraph,dp,ep", 512),
                                             M: ("4156070", "cudagraph,dp,ep", 1024, "4144954", "cudagraph,dp,ep", 512)}),
        ("Weights", "FP8 weights, EP", {Q: same("4115850", "cudagraph,ep,fp8w", 512), M: noq, G: "ships in MXFP4", B: "the checkpoint is FP8"}),
        ("", "FP8 weights, TP (our plugin)", {Q: same("4115850", "cudagraph,fp8tp", 512), M: noq, G: "ships in MXFP4", B: "the checkpoint is FP8; loads in stock vLLM"}),
        ("", "INT4 weights, EP", {Q: same("4088844", "cudagraph,ep,int4w", 256), M: noq}),
        ("Kernels", "FlashInfer attention", {Q: same("4108474", "cudagraph,attnflashinfer", 256), M: same("4108475", "cudagraph,attnflashinfer", 256),
                                             G: "not offered for this model in the container"}),
        ("", "Triton attention", {Q: same("4108474", "cudagraph,attntriton_attn", 256), M: same("4108475", "cudagraph,attntriton_attn", 256)}),
        ("", "vLLM's H200 MoE kernel settings", {Q: same("4171837", "cudagraph,moecfgh200", 512), M: same("4171841", "cudagraph,moecfgh200", 512),
                                                 G: "MXFP4 kernel has no such settings", B: same("4171842", "cudagraph,fp8kv,moecfgh200", 512, "cudagraph,fp8kv")}),
        ("", "Our GH200-tuned MoE settings", {Q: same("4171837", "cudagraph,moecfggh200", 512), M: same("4171841", "cudagraph,moecfggh200", 512)}),
        ("Scheduler", "Prefill budget 2,048 tokens", {Q: same("4088844", "cudagraph,chunk2048", 256), M: same("4092024", "cudagraph,chunk2048", 256)}),
        ("", "Prefill budget 32,768 tokens", {Q: same("4088844", "cudagraph,chunk32768", 256), M: same("4092024", "cudagraph,chunk32768", 256)}),
    ]
    models, W, x0, cw, ch, y = (Q, M, G, B), 1060, 300, 180, 30, 128
    ramp = [(BLUE, "#5d9be6", "#a9cbf3", "#dbe9fa"), (RED, "#f07676", "#f6abab", "#fbdcdc")]
    def colour(d):
        if abs(d) < 3:
            return "#f1f1f1", INK2
        k = 0 if abs(d) >= 50 else 1 if abs(d) >= 15 else 2 if abs(d) >= 7 else 3
        return ramp[d < 0][k], SURF if k < 2 else INK
    b, lx = "", 28
    for c, l in ((ramp[0][0], "gain ≥ 50%"), (ramp[0][1], "15–50%"), (ramp[0][2], "7–15%"), (ramp[0][3], "3–7%"), ("#f1f1f1", "within ±3%: noise"),
                 (ramp[1][3], "loss 3–7%"), (ramp[1][2], "7–15%"), (ramp[1][1], "15–50%"), (ramp[1][0], "≥ 50%")):
        b += '<rect x="%d" y="79" width="12" height="12" rx="3" fill="%s" stroke="%s"/>' % (lx, c, AXIS if c == "#f1f1f1" else c) + text(lx + 17, 89.5, l, size=11.5)
        lx += 17 + len(l) * 6.3 + 18
    for i, m in enumerate(models):
        b += text(x0 + cw * (i + .5), y, NAME[m], "middle", fill=INK, size=12.5, weight=650)
    y += 6
    for grp, label, cells in rows:
        if grp:
            y += 12
            b += text(28, y + 16, grp.upper(), fill=INK3, size=10.5, weight=650, extra=' letter-spacing="0.7"')
            b += '<line x1="%d" x2="%d" y1="%d" y2="%d" stroke="%s"/>' % (x0, W - 28, y + 12, y + 12, GRID)
            y += 22
        b += text(x0 - 14, y + ch / 2 + 3, label, "end", fill=INK, size=12.5)
        for i, m in enumerate(models):
            cx, cell, w = x0 + cw * i + 2, cells.get(m), cw - 4
            mid = cx + w / 2
            if isinstance(cell, tuple):
                job, lv, c, rj, rl, rc = cell
                a, v = mean(rj, rl, rc), mean(job, lv, c)
                if a is None or v is None:
                    b += '<rect x="%.1f" y="%d" width="%d" height="%d" rx="5" fill="none" stroke="%s" stroke-dasharray="4 3">%s</rect>' % (
                        cx, y, w, ch - 3, INK3, tip("pending: job %s" % job)) + text(mid, y + ch / 2 + 3, "TBD", "middle", fill=INK3, size=12, weight=650)
                    continue
                d, cgrow = 100 * (v / a - 1), lv == "cudagraph" and rl == "baseline"
                fill, ink = colour(d)
                s = "%.1f×" % (v / a) if cgrow else pct(d)
                b += '<rect x="%.1f" y="%d" width="%d" height="%d" rx="5" fill="%s">%s</rect>' % (cx, y, w, ch - 3, fill, tip(
                    "%s, %s: %s (%s against %s tokens/s per GPU, %s requests at once, job %s)" % (NAME[m], label, s, num(v), num(a), "{:,}".format(c), job)))
                b += text(mid, y + ch / 2 + 3, s, "middle", fill=ink, size=12.5, weight=650)
                if c != 512:
                    b += text(cx + w - 8, y + ch / 2 + 2.5, "at {:,}".format(c), "end", fill=ink, size=9.5, extra=' opacity=".75"')
            else:
                b += '<rect x="%.1f" y="%d" width="%d" height="%d" rx="5" fill="none" stroke="%s">%s</rect>' % (
                    cx, y, w, ch - 3, GRID, tip(cell or "not run")) + text(mid, y + ch / 2 + 3, "–", "middle", fill=INK3, size=12)
        y += ch
    save("serve_matrix", W, y + 58, "Every serving lever on every model, in one view",
         "Change in generated tokens/s per GPU against vLLM's defaults (TP=4, CUDA graphs) in the same job, at 512 requests at once",
         b, "\"at 256\" or \"at 1,024\": the job measured that load instead of 512. 2-node row: against DP attention + EP on 1 node at the same requests per engine. "
            "– : not run or does not apply (hover for the reason). Values are means of 2 or 3 repeats; within ±3% is inside the run-to-run noise. Qwen3-235B DP attention: both sides with the FP8 KV cache.")

# ---------- per-topic bar charts ----------

def cudagraph():
    bars("serve_cudagraph", "CUDA graphs are the largest serving gain",
         "Unoptimised server against the same server with CUDA graphs, TP=4, random-token prompts",
         [("unoptimised (eager)", GREY), ("CUDA graphs", BLUE)],
         groups({Q: "4083785", M: "4083786"}, "baseline", "cudagraph", ratio),
         "Generated tokens/s per GPU, bars are means of 2 repeats, whiskers their range. 1,024 tokens in, 512 out.")

def tp_ep():
    bars("serve_tp_ep", "Expert parallelism never beats tensor parallelism on one node",
         "Experts sliced across GPUs (TP) or placed whole on one GPU each (EP), CUDA graphs, real-text prompts",
         [("TP", BLUE), ("EP", ORANGE)],
         groups({Q: "4087619", M: "4087620"}, "cudagraph", "cudagraph,ep", lambda a, b: "EP " + change(a, b)),
         "Generated tokens/s per GPU, means of 2 repeats, whiskers their range. Qwen3 has 128 experts of width 768, Mixtral 8 of width 14,336.")

def best():
    bars("serve_best", "At 256 requests at once, optimised serving is 1.6× to 7.3× the unoptimised server",
         "Unoptimised server against CUDA graphs + FP8 KV cache + prefill budget 32,768, TP=4, real-text prompts",
         [("unoptimised (eager)", GREY), ("optimised", BLUE)],
         groups({Q: "4101746", M: "4101748"}, "baseline", "cudagraph,fp8kv,chunk32768", ratio),
         "Generated tokens/s per GPU, means of 2 repeats, whiskers their range, both servers in the same job (4101746, 4101748).")

def peak():
    g = []
    for m, job in ((Q, "4108481"), (M, "4108485")):
        for c in (256, 512):
            a, b = pt(job, "cudagraph", c), pt(job, "cudagraph,fp8kv", c)
            g.append(((NAME[m], "%d requests at once" % c), [a, b], change(a, b)))
    bars("serve_peak", "The FP8 KV cache adds 3–4% at both loads, ahead in every repeat",
         "TP=4 with CUDA graphs, with and without the FP8 KV cache, real-text prompts",
         [("CUDA graphs", BLUE), ("CUDA graphs + FP8 KV cache", ORANGE)], g,
         "Generated tokens/s per GPU, means of 3 repeats, whiskers their range (jobs 4108481, 4108485).")

def peak_ratio():
    g = []
    for m, base, top in ((Q, "4113255", "4108481"), (M, "4113256", "4108485")):
        a, b = pt(base, "baseline", 512), pt(top, "cudagraph,fp8kv", 512)
        g.append(((NAME[m], "512 requests at once"), [a, b], ratio(a, b)))
    bars("serve_peak_ratio", "At 512 requests at once the gain over the unoptimised server shrinks",
         "Unoptimised server (eager, TP=4) against CUDA graphs + FP8 KV cache, real-text prompts",
         [("unoptimised (eager)", GREY), ("CUDA graphs + FP8 KV cache", BLUE)], g,
         "Generated tokens/s per GPU, whiskers the range of the repeats. Unoptimised: 2 repeats (jobs 4113255, 4113256); best: 3 (4108481, 4108485).", W=880)

def gptoss():
    g = [((NAME[G], "%d requests at once" % c), [pt("4113254", "baseline", c), pt("4113254", "cudagraph", c)],
          ratio(pt("4113254", "baseline", c), pt("4113254", "cudagraph", c))) for c in (256, 512)]
    bars("serve_gptoss", "gpt-oss-120b: CUDA graphs give 2.9× at 256 and 2.0× at 512 requests at once",
         "Unoptimised server against CUDA graphs, TP=4, MXFP4 weights, real-text prompts",
         [("unoptimised (eager)", GREY), ("CUDA graphs", BLUE)], g,
         "Generated tokens/s per GPU, means of 3 repeats, whiskers their range (job 4113254).", W=880)

def big():
    job, L = "4171842", ("baseline", "cudagraph", "cudagraph,fp8kv")
    g = [((NAME[B], "%d requests at once" % c), [pt(job, l, c) for l in L], ratio(pt(job, L[0], c), pt(job, L[2], c))) for c in (32, 256, 512)]
    bars("serve_235b_ladder", "Qwen3-235B-A22B (FP8): CUDA graphs carry low load, the FP8 KV cache high load",
         "Unoptimised server, vLLM's defaults and the FP8 KV cache, TP=4, all in job 4171842, real-text prompts; above: best against unoptimised",
         [("unoptimised (eager)", GREY), ("CUDA graphs", LBLUE), ("CUDA graphs + FP8 KV cache", BLUE)], g,
         "Generated tokens/s per GPU, means of 2 repeats, whiskers their range.", W=880)

def cg1024():
    g = []
    for m, job in ((Q, "4115844"), (M, "4115845")):
        for c in (512, 1024):
            v = [pt(job, l, c) for l in ("cudagraph", "cudagraph,cg1024", "cudagraph,cg1024,fp8kv")]
            g.append(((NAME[m], "{:,} requests at once".format(c)), v, change(v[0], v[1])))
    bars("serve_cg1024", "Graphs up to batch 1,024 recover the drop at 1,024 requests on Qwen3 (+23%), little on Mixtral (+3%)",
         "TP=4, CUDA graphs captured up to batch 512 (vLLM's default) or 1,024, real-text prompts; above: graphs to 1,024 against to 512",
         [("graphs up to 512 (default)", BLUE), ("graphs up to 1,024", ORANGE), ("graphs up to 1,024 + FP8 KV cache", AQUA)], g,
         "Generated tokens/s per GPU, means of 3 repeats, whiskers their range; Qwen3 in job 4115844, Mixtral in job 4115845.")

def nodes():
    g = []
    for m, one, two in ((Q, "4144953", "4156069"), (M, "4144954", "4156070")):
        for c in (128, 256, 512):
            a, b = pt(one, "cudagraph,dp,ep", c), pt(two, "cudagraph,dp,ep", 2 * c)
            g.append(((NAME[m], "%d per engine" % (c // 4)), [a, b], change(a, b)))
    bars("serve_nodes", "EP over two nodes: Qwen3 loses 53–60%, Mixtral 31–45% against one node",
         "One engine per GPU with EP at the same requests per engine; vLLM's all-to-all (all-gather + reduce-scatter) over Slingshot",
         [("1 node, 4 GPUs", BLUE), ("2 nodes, 8 GPUs", ORANGE)], g,
         "Generated tokens/s per GPU, real-text prompts, means of 3 repeats, whiskers their range. Jobs 4144953/4144954 (1 node), 4156069/4156070 (2 nodes).")

def dp():
    g = []
    for c in (128, 256, 512):
        v = [pt("4144953", l, c) for l in ("cudagraph", "cudagraph,dp,ep", "cudagraph,dp")]
        g.append(((NAME[Q], "%d requests at once" % c), v, "DP attn " + change(v[0], v[2])))
    for c in (128, 256, 512):
        v = [pt("4144954", l, c) for l in ("cudagraph", "cudagraph,dp,ep")]
        g.append(((NAME[M], "%d requests at once" % c), v, "EP " + change(v[0], v[1])))
    bars("serve_dp", "At high load DP attention overtakes TP on Qwen3; with EP it never does on Mixtral",
         "TP=4 against one engine per GPU for attention (DP), experts placed whole (EP) or sliced as in TP, CUDA graphs, real-text prompts",
         [("TP=4", BLUE), ("DP attention + EP", ORANGE), ("DP attention, experts sliced", AQUA)], g,
         "Generated tokens/s per GPU, means of 3 repeats, whiskers their range (jobs 4144953, 4144954). Mixtral with sliced experts, run later at 512 and 1,024: +1% and +10% over TP (job 4174778, section 5).", W=1060)

def batching():
    W, H, top, bot, pw = 880, 440, 132, 352, 330
    jobs, CONCS = [(Q, "4088845", BLUE), (M, "4092025", ORANGE), (G, "4108483", AQUA)], [32, 64, 128, 256, 512, 1024]
    b = ""
    for i, (m, _, c) in enumerate(jobs):
        x = 28 + i * 150
        b += '<line x1="%d" x2="%d" y1="86" y2="86" stroke="%s" stroke-width="2" stroke-linecap="round"/>' % (x, x + 16, c)
        b += '<circle cx="%d" cy="86" r="4" fill="%s" stroke="%s" stroke-width="2"/>' % (x + 8, c, SURF) + text(x + 22, 90, NAME[m])
    panels = [("Generated tokens/s per GPU", "out_tok_s_gpu", 5000, 1000, "{:,.0f}", "{:,.0f}"), ("Median time per token, ms", "p50_tpot_ms", 80, 20, "{:.0f}", "{:.0f} ms")]
    for p, (label, col, ymax, step, fmt, lab) in enumerate(panels):
        x0 = 72 + p * (pw + 90)
        xs = lambda c: x0 + 20 + CONCS.index(c) * (pw - 40) / 5.0
        ys = lambda v: bot - (bot - top) * v / ymax
        b += text(x0, top - 16, label, fill=INK, size=13, weight=650) + yaxis(x0, x0 + pw, top, bot, ymax, step, fmt)
        for c in CONCS:
            b += text(xs(c), bot + 20, "{:,}".format(c), "middle", fill=INK3, size=11.5)
        b += text(x0 + pw / 2, bot + 38, "requests at once", "middle", fill=INK3, size=11.5)
        for m, job, colr in jobs:
            pts = [(xs(c), ys(mean(job, "cudagraph", c, col))) for c in CONCS]
            b += '<polyline fill="none" stroke="%s" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="%s"/>' % (
                colr, " ".join("%.1f,%.1f" % q for q in pts))
            for c, q in zip(CONCS, pts):
                b += '<circle cx="%.1f" cy="%.1f" r="4.5" fill="%s" stroke="%s" stroke-width="2">%s</circle>' % (
                    q[0], q[1], colr, SURF, tip("%s, %s at once: %s" % (NAME[m], "{:,}".format(c), lab.format(mean(job, "cudagraph", c, col)))))
            b += text(pts[-1][0] + 10, pts[-1][1] + 4, lab.format(mean(job, "cudagraph", 1024, col)), fill=INK, size=11.5, weight=650)
    save("serve_batching", W, H, "Throughput levels off by 512 requests at once on all three models",
         "Throughput and time per token as the number of concurrent requests doubles", b,
         "TP=4, CUDA graphs, real-text prompts, means of 2 repeats (jobs 4088845, 4092025, 4108483). The two Qwen3 repeats at 512 differ by 15% (4,498 and 3,866).")

# ---------- granularity sweep and the exchange model ----------

GS = ["g1", "g2", "g4", "g8", "g16"]

def gmean(m, lever, nodes, conc, col="out_tok_s_gpu"):
    v = [float(r[col]) for r in RG[m, lever, nodes, conc]]
    return sum(v) / len(v) if v else None

def comm_fit():
    alpha, pts = serve_comm.fit_alpha()
    g = [((m, "%d requests per engine" % b), [(d, [d]), (bw, [bw]), (n * alpha + bw, [n * alpha + bw])], "") for m, b, n, d, bw in pts]
    bars("serve_comm_fit", "Across nodes, vLLM's exchange costs a fixed latency per MoE layer, not bytes",
         "Extra median time per token on 2 nodes against 1 node, DP attention + EP at the same requests per engine; bars: measured and two models",
         [("measured", BLUE), ("bytes / measured bandwidth (40 GB/s)", GREY), ("+ %.2f ms per exchange, 2 per MoE layer (fitted)" % alpha, ORANGE)], g,
         "Milliseconds per decode step. Qwen3-30B-A3B has 48 MoE layers, Mixtral-8x7B 32. One parameter fitted on all six points (theory/serve_comm.py); "
         "jobs 4144953/4144954 (1 node) and 4156069/4156070 (2 nodes).", W=1060)

def granularity():
    alpha, _ = serve_comm.fit_alpha()
    W, H, top, bot, pw = 1060, 425, 140, 362, 420
    b = ""
    # left: extra time per step on 2 nodes, measured against the two predictions
    x0 = 80
    xs = lambda i: x0 + 30 + i * (pw - 60) / 4.0
    ext = lambda gm, n: (lambda one, many: many - one if one and many else None)(gmean(gm, "cudagraph,uniform,dp,ep", 1, 512, "p50_tpot_ms"), gmean(gm, "cudagraph,uniform,dp,ep", n, 512 * n, "p50_tpot_ms"))
    meas = {n: [ext(gm, n) for gm in GS] for n in (2, 4)}
    pv = {n: serve_comm.extra_ms("vllm", 2048, 16, 1, 128, n, alpha) for n in (2, 4)}
    ps = [serve_comm.extra_ms("sparse", 2048, 16, int(gm[1:]), 128, 2, alpha) for gm in GS]
    ymax = 5 * math.ceil(max([v for n in meas for v in meas[n] if v] + list(pv.values()) + ps) * 1.15 / 5)
    ys = lambda v: bot - (bot - top) * v / ymax
    b += text(x0, top - 18, "Extra time per decode step against 1 node, ms", fill=INK, size=13, weight=650)
    b += yaxis(x0, x0 + pw, top, bot, ymax, 5)
    for i, gm in enumerate(GS):
        b += text(xs(i), bot + 20, gm, "middle", fill=INK, size=12, weight=600)
        for n, dx, col in ((2, -15, ORANGE), (4, 15, RED)):
            v = meas[n][i]
            if v is None:
                continue
            note = " (8 experts on 16 GPUs: half hold none)" if n == 4 and gm == "g1" else ""
            b += bar(xs(i) + dx - 13, 26, ys(v), bot, col, "%s, %d nodes: measured +%.1f ms per step%s" % (gm, n, v, note))
            b += text(xs(i) + dx, bot - 10, "%.1f" % v, "middle", fill=SURF, size=10, weight=650)
            if note:
                b += text(xs(i) + dx, ys(v) - 6, "*", "middle", fill=INK, size=13, weight=650)
    for n, dash in ((2, ""), (4, ' stroke-dasharray="2 3"')):
        y = ys(pv[n])
        b += '<line x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f" stroke="%s" stroke-width="2"%s>%s</line>' % (x0, x0 + pw, y, y, INK, dash, tip("%d nodes, vLLM exchange predicted: %.1f ms" % (n, pv[n])))
        b += text(xs(1), y - 6, "%d nodes: %.1f predicted" % (n, pv[n]), "middle", fill=INK, size=10.5, weight=600)
    b += '<polyline fill="none" stroke="%s" stroke-width="2" stroke-dasharray="6 4" points="%s"/>' % (AQUA, " ".join("%.1f,%.1f" % (xs(i), ys(v)) for i, v in enumerate(ps)))
    for i, v in enumerate(ps):
        b += '<circle cx="%.1f" cy="%.1f" r="4" fill="%s" stroke="%s" stroke-width="2">%s</circle>' % (xs(i), ys(v), AQUA, SURF, tip("%s, sparse exchange on 2 nodes, predicted: %.1f ms" % (GS[i], v)))
    b += text(x0 + pw / 2, bot + 40, "granularity: g experts per token, each 1/g as wide", "middle", fill=INK3, size=11.5)
    # right: tokens/s per GPU per setting
    x1 = x0 + pw + 110
    xr = lambda i: x1 + 30 + i * (pw - 60) / 4.0
    series = [("1 GPU, no communication", "cudagraph,uniform,gpu1", 1, 128, GREY), ("TP=4", "cudagraph,uniform", 1, 512, LBLUE),
              ("DP attention + EP, 1 node", "cudagraph,uniform,dp,ep", 1, 512, BLUE), ("DP attention + EP, 2 nodes", "cudagraph,uniform,dp,ep", 2, 1024, ORANGE), ("DP attention + EP, 4 nodes", "cudagraph,uniform,dp,ep", 4, 2048, RED)]
    tv = [[gmean(gm, lv, n, c) for gm in GS] for _, lv, n, c, _ in series]
    ymax2 = max([v for row in tv for v in row if v] or [10000])
    st = nice(ymax2 / 5.0)
    ymax2 = st * math.ceil(ymax2 * 1.1 / st)
    ys2 = lambda v: bot - (bot - top) * v / ymax2
    b += text(x1, top - 18, "Generated tokens/s per GPU, 128 requests per GPU", fill=INK, size=13, weight=650) + yaxis(x1, x1 + pw, top, bot, ymax2, st)
    for i, gm in enumerate(GS):
        b += text(xr(i), bot + 20, gm, "middle", fill=INK, size=12, weight=600)
    for (lab, _, _, _, col), row in zip(series, tv):
        pts = [(xr(i), ys2(v)) for i, v in enumerate(row) if v]
        if len(pts) > 1:
            b += '<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>' % (col, " ".join("%.1f,%.1f" % q for q in pts))
        for i, v in enumerate(row):
            if v:
                b += '<circle cx="%.1f" cy="%.1f" r="4.5" fill="%s" stroke="%s" stroke-width="2">%s</circle>' % (xr(i), ys2(v), col, SURF, tip("%s, %s: %s" % (GS[i], lab, num(v))))
    if not any(v for row in tv for v in row):
        b += text(x1 + pw / 2, (top + bot) / 2, "TBD: granularity sweep pending", "middle", fill=INK3, size=13, weight=650)
    b += text(x1 + pw / 2, bot + 40, "granularity", "middle", fill=INK3, size=11.5)
    b += legend([("1 GPU", GREY), ("TP=4", LBLUE), ("DP + EP: 1 node", BLUE), ("2 nodes", ORANGE), ("4 nodes", RED), ("sparse exchange, 2 nodes, predicted", AQUA)])
    save("serve_granularity", W, H + 20, "Granularity sweep: same work per token, experts from 8 × 8,192 (g1) to 128 × 512 (g16)",
         "Training's g1–g16 shapes served by vLLM with random weights and uniform routing, 128 requests per GPU; left: n nodes minus 1 node, measured against predicted", b,
         "Predictions made before each run from the Qwen3 and Mixtral points (%.2f ms per inter-node exchange + bytes at the measured 40 GB/s on 2 nodes, 25 GB/s on 4; theory/serve_comm.py): "
         "vLLM sends every token to every GPU, so its cost is the same for every g; a sparse exchange grows with the experts per token. 4 nodes cost more than predicted: the latency per exchange grows with the GPUs. "
         "* g1 on 4 nodes: 8 experts on 16 GPUs, half hold none." % alpha)

def imbalance():
    pts = []
    for b, kind in ((64, "fit"), (128, "fit"), (32, "test")):
        for gm in GS:
            dp, ep = gmean(gm, "cudagraph,uniform,dp", 1, 4 * b), gmean(gm, "cudagraph,uniform,dp,ep", 1, 4 * b)
            if dp and ep:
                pts.append((gm, b, kind, serve_comm.imbalance(int(gm[1:]), b, trials=300), 100 * (1 - ep / dp)))
    fit = [p for p in pts if p[2] == "fit"]
    f = sum(x * y for *_, x, y in fit) / sum(x * x for *_, x, y in fit)
    W, x0, x1, top, bot = 880, 90, 840, 130, 420
    lim = 5 * math.ceil(max(max(p[3], p[4]) for p in pts) * 1.1 / 5)
    X = lambda v: x0 + (x1 - x0) * v / lim
    Y = lambda v: bot - (bot - top) * v / lim
    b = yaxis(x0, x1, top, bot, lim, 5, "{:.0f}%")
    for t in range(0, lim + 1, 5):
        b += text(X(t), bot + 18, "%d%%" % t, "middle", fill=INK3, size=11)
    b += text((x0 + x1) / 2, bot + 38, "busiest GPU's extra expert load under uniform routing, simulated", "middle", fill=INK3, size=11.5)
    b += text(x0, top - 14, "EP's loss against sliced experts, measured", fill=INK, size=13, weight=650)
    b += '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-dasharray="2 3"/>' % (X(0), Y(0), X(lim), Y(lim), AXIS)
    b += text(X(lim * 0.93), Y(lim * 0.93) - 8, "if the whole step were expert work", "end", fill=INK3, size=10.5)
    b += '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="2" stroke-dasharray="6 4"/>' % (X(0), Y(0), X(lim), Y(f * lim), INK)
    b += text(X(lim * 0.97), Y(f * lim * 0.97) - 12, "measured = %.2f × simulated" % f, "end", fill=INK, size=11, weight=650)
    b += text(X(4.8), Y(0.9), "unlabelled: g4 to g16, and g2 at 128 per GPU", fill=INK3, size=10.5)
    col = {32: AQUA, 64: ORANGE, 128: BLUE}
    for gm, bb, kind, x, y in pts:
        c = col[bb]
        b += '<circle cx="%.1f" cy="%.1f" r="5.5" fill="%s" stroke="%s" stroke-width="2">%s</circle>' % (X(x), Y(y), c if kind == "test" else SURF, c, tip(
            "%s, %d requests per GPU: simulated %.1f%%, measured %.1f%%%s" % (gm, bb, x, y, ", predicted before the run" if kind == "test" else "")))
        if x > 7:
            b += text(X(x) + 9, Y(y) + 4, gm, fill=INK2, size=10.5)
    b += legend([("64 per GPU, fitted", None), ("128 per GPU, fitted", None), ("32 per GPU, predicted before the run", AQUA)])
    b = b.replace('fill="%s" stroke="%s" stroke-dasharray="3 2"/>' % (SURF, INK3), 'fill="%s" stroke="%s" stroke-width="2"/>' % (SURF, ORANGE), 1).replace(
        'fill="%s" stroke="%s" stroke-dasharray="3 2"/>' % (SURF, INK3), 'fill="%s" stroke="%s" stroke-width="2"/>' % (SURF, BLUE), 1)
    save("serve_imbalance", W, bot + 84, "With EP, the busiest GPU sets the step: coarse experts lose more, as the load imbalance predicts",
         "Training's g1–g16 shapes on 1 node, uniform routing; EP (whole experts per GPU) against DP attention with experts sliced, at the same requests per GPU", b,
         "Simulation in theory/serve_comm.py (imbalance). Line: least squares through zero on the hollow points, fitted after the 64 and 128 points were measured; the 32-per-GPU points (g1, g2, g16) were predicted before they ran. "
         "256 per GPU is left out: the servers are past their peak there and repeats spread up to 25%.")

def scaling():
    alpha, _ = serve_comm.fit_alpha()
    W, top, bot, pw = 1060, 140, 380, 420
    b = ""
    for p, per in enumerate((64, 128)):
        x0 = 80 + p * (pw + 110)
        xs = lambda n: x0 + 40 + (pw - 130) * {1: 0, 2: 0.5, 4: 1}[n]
        pre = {n: serve_comm.extra_ms("vllm", 2048, 16, 4, per, n, alpha) if n > 1 else 0 for n in (1, 2, 4)}
        ring = {n: serve_comm.extra_ms_ring("vllm", 2048, 16, 4, per, n, alpha) if n > 1 else 0 for n in (1, 2, 4)}
        meas = [(gm, n, gmean(gm, "cudagraph,uniform,dp,ep", n, 4 * per * n, "p50_tpot_ms") - gmean(gm, "cudagraph,uniform,dp,ep", 1, 4 * per, "p50_tpot_ms"))
                for gm in GS for n in (2, 4) if gmean(gm, "cudagraph,uniform,dp,ep", n, 4 * per * n) and gmean(gm, "cudagraph,uniform,dp,ep", 1, 4 * per)]
        ymax = 5 * math.ceil(max([v for *_, v in meas] + list(ring.values())) * 1.15 / 5)
        ys = lambda v: bot - (bot - top) * v / ymax
        b += text(x0, top - 18, "%d requests per GPU" % per, fill=INK, size=13, weight=650) + yaxis(x0, x0 + pw, top, bot, ymax, 5)
        for n in (1, 2, 4):
            b += text(xs(n), bot + 20, "%d node%s, %d GPUs" % (n, "s" if n > 1 else "", 4 * n), "middle", fill=INK, size=12, weight=600)
        for d, col, dash, lab in ((pre, INK, "", "predicted before the run"), (ring, ORANGE, ' stroke-dasharray="6 4"', "latency per exchange grows with the ring, fitted after")):
            b += '<polyline fill="none" stroke="%s" stroke-width="2"%s points="%s"/>' % (col, dash, " ".join("%.1f,%.1f" % (xs(n), ys(d[n])) for n in (1, 2, 4)))
            b += text(x0 + pw - 2, ys(d[4]) + 4, "%.1f" % d[4], "end", fill=col, size=11, weight=650)
        for i, (gm, n, v) in enumerate(meas):
            j = GS.index(gm) - 2
            off = gm == "g1" and n == 4
            b += '<circle cx="%.1f" cy="%.1f" r="5" fill="%s" stroke="%s" stroke-width="2">%s</circle>' % (xs(n) + 12 * j, ys(v), SURF if off else BLUE, BLUE if off else SURF, tip(
                "%s, %d nodes: +%.1f ms per step%s" % (gm, n, v, " (8 experts on 16 GPUs: half hold none)" if off else "")))
            if n == 4:
                cx = xs(n) + 12 * j
                b += {"g1": text(cx - 9, ys(v) + 4, gm, "end", fill=INK2, size=10.5), "g4": text(cx, ys(v) + 19, gm, "middle", fill=INK2, size=10.5),
                      "g16": text(cx + 9, ys(v) + 4, gm, fill=INK2, size=10.5)}.get(gm, "")
        b += text(x0 + pw / 2, bot + 40, "", "middle")
    b += legend([("measured, g1 to g16", BLUE), ("predicted before the run (0.21 ms per exchange + bytes)", INK), ("latency growing with the GPUs, fitted after", ORANGE)])
    save("serve_scaling", W, bot + 62, "The cost of each added node: two nodes as predicted, four nodes more than predicted",
         "Extra median time per decode step against 1 node, training's g1–g16 shapes, DP attention + EP, uniform routing", b,
         "Predicted line: the model fitted on Qwen3 and Mixtral (2 nodes) with the measured all-to-all bandwidth (40 GB/s on 8 GPUs, 25 GB/s on 16). Dashed: the same with the latency per exchange "
         "scaled by the ring steps (15 on 16 GPUs against 7 on 8), an explanation found after the 4-node run. On 2 nodes the dots run g1 to g16 from left to right. Hollow: g1 on 4 nodes, where half the GPUs hold no expert.")

# ---------- per-lever change charts ----------

def levers(name, job, rows, title, sub="Each serving lever on its own, on top of TP=4 with CUDA graphs, real-text prompts", concs=(32, 256), reps=2):
    W, rh, y0, x00, pw, n = 880, 32, 150, 230, 286, len(rows)
    ds = [100 * (v / mean(job, "cudagraph", c) - 1) for c in concs for lv, _ in rows for v in vals(job, lv, c)]
    lo, hi = min(-10, 10 * math.floor((min(ds) - 7) / 10)), max(10, 10 * math.ceil((max(ds) + 7) / 10))
    b = legend([("faster", BLUE), ("slower", RED), ("within ±3%, the run-to-run noise", GREY)])
    for p, c in enumerate(concs):
        x0 = x00 + p * (pw + 44)
        xs = lambda d: x0 + pw * (d - lo) / float(hi - lo)
        ref = mean(job, "cudagraph", c)
        b += text(x0, y0 - 30, "%d requests at once" % c, fill=INK, size=13, weight=650)
        b += text(x0, y0 - 14, "reference: %s tokens/s per GPU" % num(ref), fill=INK3, size=11)
        for t in range(lo, hi + 1, 10):
            b += '<line x1="%.1f" x2="%.1f" y1="%d" y2="%d" stroke="%s"/>' % (xs(t), xs(t), y0 - 4, y0 + n * rh, AXIS if t == 0 else GRID)
            b += text(xs(t), y0 + n * rh + 16, pct(t), "middle", fill=INK3, size=11)
        for j, (lv, label) in enumerate(rows):
            y, rv = y0 + j * rh, vals(job, lv, c)
            if p == 0:
                b += text(x00 - 16, y + 18, label, "end", fill=INK, size=12.5)
            if not rv:
                b += text(xs(0) + 6, y + 18, "TBD", fill=INK3, size=11.5, weight=650)
                continue
            d, ds = 100 * (sum(rv) / len(rv) / ref - 1), [100 * (v / ref - 1) for v in rv]
            xa, xb = sorted((xs(0), xs(d)))
            w, r = xb - xa, min(4, (xb - xa) / 2)
            if d > 0:
                path = "M%.1f %d h%.1f a%.1f %.1f 0 0 1 %.1f %.1f v%.1f a%.1f %.1f 0 0 1 -%.1f %.1f H%.1f Z" % (xa, y + 5, w - r, r, r, r, r, 18 - 2 * r, r, r, r, r, xa)
            else:
                path = "M%.1f %d h-%.1f a%.1f %.1f 0 0 0 -%.1f %.1f v%.1f a%.1f %.1f 0 0 0 %.1f %.1f H%.1f Z" % (xb, y + 5, w - r, r, r, r, r, 18 - 2 * r, r, r, r, r, xb)
            b += '<path d="%s" fill="%s">%s</path>' % (path, GREY if abs(d) < 3 else BLUE if d > 0 else RED, tip(
                "%s, %d at once: %s (%s against %s; repeats %s)" % (label, c, pct(d), num(sum(rv) / len(rv)), num(ref), ", ".join(num(v) for v in rv))))
            if len(ds) > 1:
                b += whisker(y + 14, xs(min(ds)), xs(max(ds)), True)
            lx = max(xs(d), xs(max(ds))) + 6 if d > 0 else min(xs(d), xs(min(ds))) - 6
            b += text(lx, y + 18, pct(d), "start" if d > 0 else "end", fill=INK, size=11.5, weight=650)
    save(name, W, y0 + n * rh + 56, title, sub, b,
         "Change in generated tokens/s per GPU against TP + CUDA graphs in the same job (%s). Bars are means of %d repeats, whiskers their range." % (job, reps))

headline(); matrix(); comm_fit(); granularity(); imbalance(); scaling()
cudagraph(); tp_ep(); batching(); best(); peak(); peak_ratio(); gptoss(); big(); cg1024(); nodes(); dp()
LEVERS = [("cudagraph,fp8kv", "FP8 KV cache"), ("cudagraph,ep", "EP, BF16 weights"), ("cudagraph,ep,fp8w", "EP + FP8 weights"),
          ("cudagraph,ep,int4w", "EP + INT4 weights"), ("cudagraph,chunk2048", "prefill budget 2,048"), ("cudagraph,chunk32768", "prefill budget 32,768")]
EPS = [("cudagraph,ep", "EP"), ("cudagraph,ep,rr", "EP, round-robin flag"), ("cudagraph,ep,ebal", "EP, balance logged"), ("cudagraph,ep,eplb", "EP + EPLB")]
ATT = [("cudagraph,attnflashinfer", "FlashInfer"), ("cudagraph,attntriton_attn", "Triton")]
MOE = [("cudagraph,moecfgh200", "H200 settings"), ("cudagraph,moecfggh200", "GH200-tuned settings"), ("cudagraph,ep", "EP"), ("cudagraph,ep,moecfggh200", "EP, GH200-tuned settings")]
LONG = [("cudagraph,fp8kv", "FP8 KV cache"), ("cudagraph,chunk32768", "prefill budget 32,768")]
UNI = [("cudagraph,uniform", "TP, uniform routing"), ("cudagraph,ep", "EP"), ("cudagraph,ep,uniform", "EP, uniform routing"),
       ("cudagraph,dp", "DP attention, experts sliced"), ("cudagraph,dp,ep", "DP attention + EP")]
UNISUB = "Against TP with CUDA graphs; uniform routing replaces the router with random experts (text is meaningless, cost is not)"
MOESUB = "Against TP with CUDA graphs and vLLM's fallback MoE kernel settings, real-text prompts"
levers("serve_levers", "4088844", LEVERS, "Qwen3-30B-A3B: only the FP8 KV cache beats the reference at high load")
levers("serve_levers_mixtral", "4092024", [LEVERS[0]] + LEVERS[4:], "Mixtral-8x7B: no setting beats the reference by more than the noise")
levers("serve_attn", "4108474", ATT, "Qwen3-30B-A3B: the default attention kernel (FlashAttention) is the fastest",
       "Other attention kernels against the default, TP=4 with CUDA graphs, real-text prompts")
levers("serve_attn_mixtral", "4108475", ATT, "Mixtral-8x7B: no attention kernel beats the default (FlashAttention)",
       "Other attention kernels against the default, TP=4 with CUDA graphs, real-text prompts")
levers("serve_eplb", "4113371", EPS, "Qwen3-30B-A3B: vLLM's expert load balancing makes EP slower, not faster",
       "EP settings against TP, all with CUDA graphs, real-text prompts; EPLB moves experts every 500 steps")
levers("serve_eplb_mixtral", "4113372", EPS, "Mixtral-8x7B: EP costs 16% at high load and EPLB does not win it back",
       "EP settings against TP, all with CUDA graphs, real-text prompts; EPLB moves experts every 500 steps")
levers("serve_long", "4113447", LONG, "Qwen3-30B-A3B, 16,384-token prompts: the FP8 KV cache gains 11% at high load",
       "Each lever on its own, on top of TP=4 with CUDA graphs, 16,384 tokens in, 512 out, real-text prompts")
levers("serve_long_mixtral", "4139688", LONG, "Mixtral-8x7B, 16,384-token prompts: the FP8 KV cache gains 6% and cuts the first-token wait 13-fold",
       "Each lever on its own, on top of TP=4 with CUDA graphs, 16,384 tokens in, 512 out, real-text prompts")
levers("serve_uniform", "4115846", UNI, "Qwen3-30B-A3B: with uniform routing EP still trails TP (−4% at 256)", UNISUB)
levers("serve_uniform_mixtral", "4115847", UNI[:3] + UNI[4:], "Mixtral-8x7B: routing even on average still leaves EP 16% behind TP", UNISUB)
levers("serve_fp8tp", "4115850", [("cudagraph,fp8tp", "FP8 weights, TP (our plugin)"), ("cudagraph,fp8tp,fp8kv", "FP8 weights, TP + FP8 KV"),
       ("cudagraph,ep,fp8w", "FP8 weights, EP")], "Qwen3-30B-A3B: FP8 weights now load under TP=4, but run 13–15% slower than BF16",
       "Against BF16 TP with CUDA graphs, real-text prompts; FP8 under TP uses the Triton kernel with 64×64 blocks", (256, 512), 3)
levers("serve_place", "4143538", [("cudagraph,ep", "EP, vLLM's placement"), ("cudagraph,ep,placerr", "EP, round robin"),
       ("cudagraph,ep,placegreedy", "EP, load-aware placement")], "Qwen3-30B-A3B: load-aware placement recovers 2–4 points of EP's loss, TP still wins",
       "Against TP with CUDA graphs, real-text prompts; placement map fitted offline on another job's expert load", (32, 256), 3)
levers("serve_moecfg", "4143611", [("cudagraph,moecfgh200", "H200 kernel settings"), ("cudagraph,fp8kv,moecfgh200", "H200 settings + FP8 KV")],
       "Qwen3-30B-A3B: vLLM's H200 MoE kernel settings do not help on the GH200", MOESUB, (256, 512), 3)
levers("serve_moecfg_mixtral", "4143612", [("cudagraph,moecfgh200", "H200 kernel settings"), ("cudagraph,fp8kv,moecfgh200", "H200 settings + FP8 KV")],
       "Mixtral-8x7B: vLLM's H200 MoE kernel settings gain 5% at 512 requests at once", MOESUB, (256, 512), 3)
levers("serve_tuned", "4171837", MOE, "Qwen3-30B-A3B: our GH200-tuned MoE kernel settings are slower than vLLM's fallback", MOESUB, (256, 512), 3)
levers("serve_tuned_mixtral", "4171841", MOE[:3], "Mixtral-8x7B: the H200 settings gain 6%, our GH200-tuned ones lose 10% at 256", MOESUB, (256, 512), 3)
levers("serve_235b", "4171842", [("cudagraph,fp8kv", "FP8 KV cache"), ("cudagraph,fp8kv,moecfgh200", "FP8 KV + H200 settings"), ("cudagraph,ep", "EP")],
       "Qwen3-235B-A22B (FP8): the FP8 KV cache gains 24% at 512 requests at once",
       "Each lever against TP=4 with CUDA graphs (vLLM's defaults), real-text prompts", (256, 512), 2)
levers("serve_gptoss_levers", "4113254", [("cudagraph,ep", "EP"), ("cudagraph,fp8kv", "FP8 KV cache")], "gpt-oss-120b: neither EP nor the FP8 KV cache helps",
       "Each lever on its own, on top of TP=4 with CUDA graphs, MXFP4 weights, real-text prompts", (256, 512), 3)
print("wrote %s/serve_*.svg" % OUT)
