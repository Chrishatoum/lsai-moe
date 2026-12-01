import csv, os

# Training-optimisation charts for docs/results.md, drawn as plain SVG (no dependencies).
OUT = "docs/img"
INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
MODELS = ["g1", "g2", "g4", "g8", "g16"]
RAMP = dict(zip(MODELS, ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]))  # finer = darker
NODES = [1, 2, 4, 8]
GG = "grouped_gemm"

D = {}  # (lever, model, nodes) -> tokens/s/GPU of the latest finished run
for r in csv.DictReader(open("results/train.csv")):
    if r["status"] == "ok" and r["layers"] == "16":
        D[r["lever"], r["model"], int(r["nodes"])] = int(r["tok_s_gpu"])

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

lines(); heat(); bars()
print("wrote %s/{grouped_gemm,levers,combined}.svg" % OUT)
