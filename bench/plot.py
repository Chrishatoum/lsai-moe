import csv, glob, os, re, statistics as st
from pathlib import Path

# Training-optimisation charts for docs/results.md, drawn as plain SVG (no dependencies).
OUT = "docs/img"
INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
MODELS = ["g1", "g2", "g4", "g8", "g16"]
RAMP = dict(zip(MODELS, ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]))  # finer = darker
NODES = [1, 2, 4, 8]
GG = "grouped_gemm"

D = {}     # (lever, model, nodes) -> tokens/s/GPU of latest finished 16-layer run
BIG = {}   # (source, lever, nodes) -> (tok_s_gpu, tflops_gpu) of latest finished 24-layer big run
GPTOSS = {}  # (source, lever, nodes) -> (tok_s_gpu, tflops_gpu) of latest finished 36-layer gptoss120b run
for r in csv.DictReader(open("results/train.csv")):
    if r["status"] != "ok":
        continue
    if r["layers"] == "16":
        D[r["lever"], r["model"], int(r["nodes"])] = int(r["tok_s_gpu"])
    elif r["model"] == "big" and r["layers"] == "24":
        BIG["flat", r["lever"], int(r["nodes"])] = (int(r["tok_s_gpu"]), float(r["tflops_gpu"]))
    elif r["model"] == "gptoss120b" and r["layers"] == "36":
        GPTOSS["flat", r["lever"], int(r["nodes"])] = (int(r["tok_s_gpu"]), float(r["tflops_gpu"]))

H = {}  # (mode, lever, model, nodes) -> (tok_s_gpu, tflops_gpu) from proto/hier_a2a/meg-*.out
for f in sorted(glob.glob("proto/hier_a2a/meg-*.out")):
    txt = Path(f).read_text(errors="ignore")
    m = re.search(r"^HIER_MEGATRON (.*)$", txt, re.M)
    if not m:
        continue
    h = dict(kv.split("=", 1) for kv in m.group(1).split())
    ms = [float(x) for x in re.findall(r"elapsed time per iteration \(ms\): ([\d.]+)", txt)]
    tf = [float(x) for x in re.findall(r"throughput per GPU \(TFLOP/s/GPU\): ([\d.]+)", txt)]
    if len(ms) < 15 or "gbs" not in h:
        continue
    it = st.mean(ms[-5:]) / 1000
    tok = round(int(h["gbs"]) * int(h["seq"]) / it / int(h["gpus"]))
    tfl = round(st.mean(tf[-5:]), 1) if tf else 0.0
    if h.get("layers") == "24" and h["model"] == "big":
        BIG[h["mode"], h["lever"], int(h["nodes"])] = (tok, tfl)
    elif h.get("layers") == "36" and h["model"] == "gptoss120b":
        GPTOSS[h["mode"], h["lever"], int(h["nodes"])] = (tok, tfl)
    elif h.get("layers") == "16":
        H[h["mode"], h["lever"], h["model"], int(h["nodes"])] = (tok, tfl)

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

def yaxis(x0, x1, top, bot, ymax, step, labels=True):
    s = ""
    for t in range(0, ymax + 1, step):
        y = bot - (bot - top) * t / ymax
        s += '<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" stroke="%s"/>' % (x0, x1, y, y, AXIS if t == 0 else GRID)
        if labels:
            s += text(x0 - 8, y + 4, "%dK" % (t // 1000) if t else "0", "end")
    return s

def lines():
    W, H, top, bot, ymax, pw = 860, 404, 116, 340, 30000, 372
    b = ""
    for i, m in enumerate(MODELS):
        x = 24 + i * 62
        b += '<line x1="%d" x2="%d" y1="72" y2="72" stroke="%s" stroke-width="2" stroke-linecap="round"/>' % (x, x + 16, RAMP[m])
        b += '<circle cx="%d" cy="72" r="4" fill="%s" stroke="%s" stroke-width="2"/>' % (x + 8, RAMP[m], SURF) + text(x + 22, 76, m)
    b += text(24 + 5 * 62, 76, "experts get finer from g1 to g16")
    for p, (lever, label) in enumerate([("baseline", "No optimisations"), (GG, "Grouped GEMM")]):
        x0 = 56 + p * (pw + 36)
        xs = lambda n: x0 + 24 + NODES.index(n) * (pw - 24 - 44) / 3
        ys = lambda v: bot - (bot - top) * v / ymax
        b += text(x0, top - 14, label, fill=INK, size=13, weight=600) + yaxis(x0, x0 + pw, top, bot, ymax, 10000, p == 0)
        for n in NODES:
            b += text(xs(n), bot + 20, "%d node%s" % (n, "s" if n > 1 else ""), "middle")
        for m in MODELS:
            pts = [(xs(n), ys(D[lever, m, n])) for n in NODES if (lever, m, n) in D]
            b += '<polyline fill="none" stroke="%s" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="%s"/>' % (
                RAMP[m], " ".join("%.1f,%.1f" % q for q in pts))
            for q in pts:
                b += '<circle cx="%.1f" cy="%.1f" r="4" fill="%s" stroke="%s" stroke-width="2"/>' % (q[0], q[1], RAMP[m], SURF)
            b += text(pts[-1][0] + 10, pts[-1][1] + 4, m, fill=INK, weight=600)
    b += text(24, H - 16, "Tokens/s per GPU. g1 and g2 stop early: they have fewer experts than there are GPUs on 4 or 8 nodes.", size=11.5)
    save("grouped_gemm", W, H, "Grouped GEMM fixes one node, not the network",
         "Training speed per GPU as the same model is spread over more nodes", b)

BINS = [(-20, "#a3262a"), (-10, "#ec4647"), (-5, "#f6aeaa"), (5, "#efefef"), (10, "#9dc8f7"), (20, "#338ced"), (10 ** 9, "#1757ac")]
LEVERS = [("overlap_a2a", "comm overlap"), ("fusion", "fusion"), ("fp8", "FP8"), ("distopt", "distributed opt."),
          ("recompute", "recompute"), ("grouplimit", "group-limited routing")]

def colour(d):
    k = 3 if abs(d) >= 20 else 2 if abs(d) >= 10 else 1 if abs(d) >= 5 else 0
    return BINS[3 + k if d > 0 else 3 - k][1]

def heat():
    W, cw, ch, x00, y0 = 860, 34, 28, 180, 150
    b = text(24, 82, "slower", size=11.5)
    for i, (_, c) in enumerate(BINS):
        b += '<rect x="%d" y="70" width="34" height="14" rx="2" fill="%s"/>' % (70 + i * 36, c)
    for i, t in enumerate(["−20", "−10", "−5", "+5", "+10", "+20"]):
        b += text(70 + (i + 1) * 36 - 1, 98, t, "middle", size=11)
    b += text(70 + 7 * 36 + 6, 82, "faster", size=11.5) + text(390, 82, "% change vs grouped GEMM alone · grey is within ±5%, the run-to-run noise", size=11.5)
    b += text(390, 98, "✕ crashed · blank not run · numbers shown from ±10%", size=11.5)
    x, cols = x00, []
    for n in NODES:
        ms = [m for m in MODELS if (GG, m, n) in D]
        b += text(x + len(ms) * (cw + 2) / 2 - 1, y0 - 26, "%d node%s" % (n, "s" if n > 1 else ""), "middle", fill=INK, weight=600)
        for m in ms:
            b += text(x + cw / 2, y0 - 8, m, "middle", size=11.5)
            cols.append((x, m, n)); x += cw + 2
        x += 14
    for j, (lv, label) in enumerate(LEVERS):
        y = y0 + j * (ch + 2)
        b += text(x00 - 12, y + ch / 2 + 4, label, "end", fill=INK)
        for x, m, n in cols:
            v = D.get((GG + "," + lv, m, n))
            if v is None:
                if lv == "overlap_a2a" and n > 1:
                    b += '<rect x="%.1f" y="%.1f" width="%d" height="%d" rx="3" fill="%s" stroke="%s"/>' % (x + .5, y + .5, cw - 1, ch - 1, SURF, AXIS)
                    b += text(x + cw / 2, y + ch / 2 + 4, "✕", "middle")
                continue
            d = int(round(100.0 * (v / D[GG, m, n] - 1)))
            b += '<rect x="%d" y="%d" width="%d" height="%d" rx="3" fill="%s"/>' % (x, y, cw, ch, colour(d))
            if abs(d) >= 10:
                b += text(x + cw / 2, y + ch / 2 + 4, ("+" if d > 0 else "−") + str(abs(d)), "middle", fill="#ffffff", size=11.5, weight=600)
    save("levers", W, y0 + 6 * (ch + 2) + 20, "Comm overlap is the only trick that helps across nodes",
         "Each trick added on its own to grouped GEMM, per model and node count", b)

def bars():
    W, H, top, bot, ymax, x0, x1 = 860, 404, 116, 340, 30000, 56, 836
    S = [(GG, "grouped GEMM", "#257de0"), (GG + ",overlap_a2a", "+ comm overlap", "#f47230"), (GG + ",fusion,overlap_a2a", "+ fusion + comm overlap", "#00b894")]
    ys = lambda v: bot - (bot - top) * v / ymax
    b, x = "", 24
    for _, label, c in S:
        b += '<rect x="%d" y="66" width="12" height="12" rx="2" fill="%s"/>' % (x, c) + text(x + 18, 76, label)
        x += 18 + len(label) * 6.7 + 22
    b += '<line x1="%d" x2="%d" y1="72" y2="72" stroke="%s" stroke-width="2"/>' % (x, x + 18, INK) + text(x + 24, 76, "same model on 1 node (grouped GEMM)")
    b += yaxis(x0, x1, top, bot, ymax, 10000)
    ms, band = MODELS[1:], (x1 - x0) / 4.0
    for i, m in enumerate(ms):
        cx, ref = x0 + band * (i + .5), D[GG, m, 1]
        for k, (lv, _, c) in enumerate(S):
            bx, by = cx - 38 + k * 26, ys(D[lv, m, 2])
            b += '<path d="M%.1f %d V%.1f a4 4 0 0 1 4 -4 h16 a4 4 0 0 1 4 4 V%d Z" fill="%s"/>' % (bx, bot, by + 4, bot, c)
        b += '<line x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f" stroke="%s" stroke-width="2"/>' % (cx - 48, cx + 48, ys(ref), ys(ref), INK)
        best = max(D[lv, m, 2] for lv, _, _ in S)
        b += text(cx, ys(ref) - 8, "best run reaches %d%%" % round(100.0 * best / ref), "middle", fill=INK, weight=600)
        b += text(cx, bot + 20, m, "middle", fill=INK)
    b += text(24, H - 16, "Tokens/s per GPU on 2 nodes. The label is the best of the three 2-node runs as a share of the 1-node speed.", size=11.5)
    save("combined", W, H, "On 2 nodes the tricks recover most of g4, half of g16",
         "Grouped GEMM alone, with comm overlap, and with fusion and comm overlap", b)

def hier():
    W, HH, top, bot, ymax, pw, gap = 860, 412, 118, 344, 25000, 244, 24
    S = [
        ("flat", "flat grouped GEMM", "#257de0"),
        ("stock", "best stock (overlap+fusion)", "#f47230"),
        ("hier", "two-stage (hier_bf16)", "#00b894"),
        ("hier_gl", "two-stage + grouplimit", "#7a5cd6"),
    ]
    ys = lambda v: bot - (bot - top) * v / ymax
    b, x = "", 24
    for _, label, c in S:
        b += '<rect x="%d" y="66" width="12" height="12" rx="2" fill="%s"/>' % (x, c) + text(x + 18, 76, label)
        x += 18 + len(label) * 6.5 + 18
    b += '<line x1="%d" x2="%d" y1="72" y2="72" stroke="%s" stroke-width="1.5" stroke-dasharray="4 3"/>' % (x, x + 16, INK2)
    b += text(x + 22, 76, "1-node gg", size=11.5)
    for p, n in enumerate([2, 4, 8]):
        x0 = 56 + p * (pw + gap)
        b += text(x0, top - 16, "%d nodes (EP=%d)" % (n, n * 4), fill=INK, size=13, weight=600)
        b += yaxis(x0, x0 + pw, top, bot, ymax, 5000, p == 0)
        band = pw / 3.0
        for i, m in enumerate(["g4", "g8", "g16"]):
            cx = x0 + band * (i + 0.5)
            ref = D[GG, m, 1]
            b += '<line x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f" stroke="%s" stroke-width="1.5" stroke-dasharray="4 3"/>' % (
                cx - 32, cx + 32, ys(ref), ys(ref), INK2)
            v_flat = D.get((GG, m, n))
            cands = [v for v in (D.get((GG + ",overlap_a2a", m, n)), D.get((GG + ",fusion,overlap_a2a", m, n))) if v]
            v_stock = max(cands) if cands else None
            v_hier = H.get(("hier_bf16", GG, m, n), (None,))[0]
            v_hgl = H.get(("hier_bf16", GG + ",grouplimit", m, n), (None,))[0]
            vals = [v_flat, v_stock, v_hier, v_hgl]
            for k, v in enumerate(vals):
                if v is None:
                    continue
                bx, by = cx - 29 + k * 15, ys(v)
                b += '<path d="M%.1f %d V%.1f a3 3 0 0 1 3 -3 h7 a3 3 0 0 1 3 3 V%d Z" fill="%s"/>' % (bx, bot, by + 3, bot, S[k][2])
            if v_flat and v_hgl:
                sp = v_hgl / float(v_flat)
                lbl = "%.2f×" % sp if sp >= 1.05 else "%.2f×" % sp
                top_v = max(v for v in vals if v)
                b += text(cx, ys(top_v) - 7, lbl, "middle", fill=INK if sp >= 1.1 else INK2, size=11, weight=600 if sp >= 1.1 else 400)
            b += text(cx, bot + 20, m, "middle", fill=INK)
    b += text(24, HH - 16, "Tokens/s per GPU (16-layer, grouped GEMM). Labels: two-stage + grouplimit vs flat gg; g4 8n overlap crashes.", size=11.5)
    save("hier_a2a", W, HH, "Two-stage token exchange recovers 72% of 1-node speed on 8 nodes",
         "Flat grouped GEMM vs best stock levers vs hierarchical NVLink+Slingshot exchange", b)

def big_chart():
    def label_for(src, lv):
        short = lv.replace("grouped_gemm", "gg").replace("overlap_a2a_nodw", "ov_nodw").replace("overlap_a2a", "overlap").replace(",", " + ")
        return short if src == "flat" else "%s + %s" % (src, short)

    def color_for(src, lv):
        if src == "hier_fp8": return "#5b3fd6"
        if src == "hier_bf16": return "#7a5cd6" if "grouplimit" in lv else "#00b894"
        if lv == "baseline": return "#b9b9b9"
        if "overlap" in lv: return "#f47230"
        return "#257de0"

    sections = []
    for n in [4, 8]:
        items = [(src, lv, v[0], v[1]) for (src, lv, nn), v in BIG.items() if nn == n]
        items.sort(key=lambda t: t[2])
        if items:
            sections.append((n, items))
    if not sections:
        return
    max_tok = max(t[2] for _, items in sections for t in items)
    xmax = int(((max_tok * 1.15) // 1000 + 1) * 1000)
    step = 1000 if xmax <= 6000 else 2000
    x0, x1, rh, gap = 292, 760, 24, 6
    xs = lambda v: x0 + (x1 - x0) * v / xmax
    b, y = "", 76
    leg = [("baseline", "#b9b9b9"), ("stock lever", "#257de0"), ("stock combined (overlap)", "#f47230"),
           ("hier_bf16", "#00b894"), ("hier + grouplimit / fp8", "#7a5cd6")]
    lx = 24
    for lbl, c in leg:
        b += '<rect x="%d" y="%d" width="12" height="12" rx="2" fill="%s"/>' % (lx, y - 6, c) + text(lx + 18, y + 4, lbl, size=11.5)
        lx += 18 + len(lbl) * 6.4 + 16
    y = 114
    for si, (n, items) in enumerate(sections):
        if si:
            y += 28
        b += text(24, y, "%d nodes (EP=%d)" % (n, n * 4), fill=INK, size=13, weight=600)
        y += 14
        top_y = y
        bot_y = y + len(items) * (rh + gap) - gap
        for t in range(0, xmax + 1, step):
            gx = xs(t)
            b += '<line x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f" stroke="%s"/>' % (gx, gx, top_y, bot_y, AXIS if t == 0 else GRID)
        for src, lv, tok, tfl in items:
            bw = max(4.0, xs(tok) - x0)
            b += text(x0 - 10, y + rh / 2 + 4, label_for(src, lv), "end", fill=INK, size=11.5)
            b += '<rect x="%.1f" y="%.1f" width="%.1f" height="%d" rx="3" fill="%s"/>' % (x0, y, bw, rh, color_for(src, lv))
            b += text(x0 + bw + 8, y + rh / 2 + 4, "{:,} ({:.0f} TF)".format(tok, tfl), "start", fill=INK2, size=11.5)
            y += rh + gap
        for t in range(0, xmax + 1, step):
            b += text(xs(t), bot_y + 16, "{:,}".format(t), "middle", size=11)
        y = bot_y + 20
    Htot = y + 36
    b += text(24, Htot - 14, "Tokens/s per GPU (and TFLOP/s/GPU) for 40.5B big (24 layers, h=4096, 64 experts, top-8, d=2048). Runs that OOMed are omitted.", size=11.5)
    save("big", 860, Htot, "40.5B headline model (big): two-stage exchange hits 2.0× (4n) and 2.4× (8n)",
         "Training speed per GPU on 4 and 8 Clariden nodes", b)

def gptoss_chart():
    items = [(src, lv, v[0], v[1]) for (src, lv, nn), v in GPTOSS.items() if nn == 8]
    if not items:
        return
    items.sort(key=lambda t: t[2])
    def label_for(src, lv):
        # All fitting gptoss120b runs share distopt + recompute_moe; strip them from the bar label for clarity
        parts = [p for p in lv.split(",") if p not in ("distopt", "recompute_moe")]
        short = " + ".join(p.replace("grouped_gemm", "gg") for p in parts)
        return short if src == "flat" else "%s + %s" % (src, short)

    def color_for(src, lv):
        if src == "hier_fp8": return "#5b3fd6"
        if src == "hier_bf16": return "#7a5cd6" if "grouplimit" in lv else "#00b894"
        return "#257de0"

    max_tok = max(t[2] for t in items)
    xmax = int(((max_tok * 1.15) // 1000 + 1) * 1000)
    step = 1000
    x0, x1, rh, gap = 276, 756, 26, 7
    xs = lambda v: x0 + (x1 - x0) * v / xmax
    b, y = "", 76
    leg = [("stock (flat a2a)", "#257de0"), ("two-stage (hier_bf16)", "#00b894"), ("two-stage + grouplimit (BF16 / FP8)", "#7a5cd6")]
    lx = 24
    for lbl, c in leg:
        b += '<rect x="%d" y="%d" width="12" height="12" rx="2" fill="%s"/>' % (lx, y - 6, c) + text(lx + 18, y + 4, lbl, size=11.5)
        lx += 18 + len(lbl) * 6.5 + 18
    y = 114
    b += text(24, y, "8 nodes (32× GH200, EP=32) — all runs use distopt + recompute_moe (67.4 GB peak)", fill=INK, size=12.5, weight=600)
    y += 16
    top_y = y
    bot_y = y + len(items) * (rh + gap) - gap
    for t in range(0, xmax + 1, step):
        gx = xs(t)
        b += '<line x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f" stroke="%s"/>' % (gx, gx, top_y, bot_y, AXIS if t == 0 else GRID)
    for src, lv, tok, tfl in items:
        bw = max(4.0, xs(tok) - x0)
        b += text(x0 - 10, y + rh / 2 + 4, label_for(src, lv), "end", fill=INK, size=11.5)
        b += '<rect x="%.1f" y="%.1f" width="%.1f" height="%d" rx="3" fill="%s"/>' % (x0, y, bw, rh, color_for(src, lv))
        b += text(x0 + bw + 8, y + rh / 2 + 4, "{:,} ({:.0f} TF)".format(tok, tfl), "start", fill=INK2, size=11.5)
        y += rh + gap
    for t in range(0, xmax + 1, step):
        b += text(xs(t), bot_y + 16, "{:,}".format(t), "middle", size=11)
    Htot = bot_y + 56
    b += text(24, Htot - 14, "Tokens/s per GPU for 115.8B gptoss120b (36L, h=2880, 128E top-4, d=2880). Non-gg baseline and overlap_nodw OOMed on 95 GiB.", size=11.5)
    save("gptoss120b", 860, Htot, "115.8B gpt-oss-120b geometry on 8 nodes: 5,169 tok/s/GPU (1.59×)",
         "Training speed per GPU across stock Megatron and two-stage hierarchical exchange", b)

lines(); heat(); bars(); hier(); big_chart(); gptoss_chart()
print("wrote %s/{grouped_gemm,levers,combined,hier_a2a,big,gptoss120b}.svg" % OUT)
