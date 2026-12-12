#!/usr/bin/env python3
"""Plain-SVG charts for exp/iso_wallclock/RESULTS.md (zero external dependencies)."""
import csv
import os

OUT = "exp/iso_wallclock/img"
INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"

# Palette matching bench/plot.py + distinct accents for routing levers
COL = {
    "g1-flat": "#7ab3ef",
    "g4-flat": "#2b7de0",
    "g8-flat": "#1654a8",
    "g16-flat": "#0b2c5c",
    "g4-hier_bf16": "#2b7de0",
    "g8-hier_bf16": "#1654a8",
    "g16-hier_bf16": "#208b8c",
    "g16-hier_fp8": "#159a5b",
    "g16-hier_bf16-gl2": "#e07b24",
    "g16-hier_bf16-gl1": "#c94a4a",
    "g8-hier_bf16-gl1": "#d97b7b",
    "g16-hier_bf16-topo0.05": "#8b5cf6",
    "g16-hier_bf16-topo0.20": "#b91c1c",
}


def load():
    summary = {}
    for r in csv.DictReader(open("exp/iso_wallclock/results_summary.csv")):
        summary[r["run"]] = r
    curves = {}
    for r in csv.DictReader(open("exp/iso_wallclock/results_curves.csv")):
        curves.setdefault(r["run"], []).append(
            {
                "step": int(r["step"]),
                "tokens_b": float(r["tokens_m"]) / 1000.0,
                "train_min": float(r["train_min"]),
                "val_loss": float(r["val_loss"]),
                "lbl": float(r["lbl"]),
                "topo": float(r["topo_unique_nodes"]),
            }
        )
    return summary, curves


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, anchor="start", fill=INK2, size=11.5, weight=400):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{fill}" '
        f'font-size="{size}" font-weight="{weight}">{esc(s)}</text>'
    )


def save(name, w, h, title, sub, body):
    os.makedirs(OUT, exist_ok=True)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" font-family="system-ui, -apple-system, \'Segoe UI\', sans-serif">'
        f"<title>{esc(title)}</title>"
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="8" fill="{SURF}" stroke="{GRID}"/>'
        + text(24, 30, title, fill=INK, size=15, weight=600)
        + text(24, 49, sub, size=12)
        + body
        + "</svg>\n"
    )
    with open(f"{OUT}/{name}.svg", "w") as f:
        f.write(svg)


def grid_xy(x0, x1, top, bot, xmin, xmax, xticks, ymin, ymax, yticks, xfmt, yfmt, ylabel=True):
    s = ""
    for yt in yticks:
        y = bot - (bot - top) * (yt - ymin) / (ymax - ymin)
        s += f'<line x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}" stroke="{AXIS if yt == ymin else GRID}"/>'
        if ylabel:
            s += text(x0 - 8, y + 4, yfmt(yt), "end", size=11)
    for xt in xticks:
        x = x0 + (x1 - x0) * (xt - xmin) / (xmax - xmin)
        s += f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{bot}" stroke="{GRID}" stroke-dasharray="2,3"/>'
        s += text(x, bot + 18, xfmt(xt), "middle", size=11)
    s += f'<line x1="{x0}" x2="{x0}" y1="{top}" y2="{bot}" stroke="{AXIS}"/>'
    s += f'<line x1="{x0}" x2="{x1}" y1="{bot}" y2="{bot}" stroke="{AXIS}"/>'
    return s


def poly(pts, color, width=2.2, dash="", markers=False):
    if not pts:
        return ""
    pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out = (
        f'<polyline fill="none" stroke="{color}" stroke-width="{width}" '
        f'stroke-linejoin="round" stroke-linecap="round"{d} points="{pstr}"/>'
    )
    if markers:
        for x, y in pts:
            out += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}" stroke="{SURF}" stroke-width="1.3"/>'
    return out


def clip_pts(raw, xmin, xmax, ymin, ymax, sx, sy):
    pts = []
    for xv, yv in raw:
        if xmin <= xv <= xmax and ymin <= yv <= ymax:
            pts.append((sx(xv), sy(yv)))
    return pts


def chart_inversion(summary, curves):
    W, H = 900, 444
    top, bot, pw = 114, 370, 376
    ymin, ymax = 2.86, 4.20
    yticks = [2.9, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.2]

    b = ""
    leg = [
        ("g1-flat", "g1 flat", ""),
        ("g4-flat", "g4 flat", ""),
        ("g8-flat", "g8 flat", ""),
        ("g16-flat", "g16 flat", ""),
        ("g8-hier_bf16", "g8 hier_bf16", "5,3"),
        ("g16-hier_bf16", "g16 hier_bf16", "5,3"),
    ]
    lx = 24
    for key, lbl, dash in leg:
        c = COL[key]
        d = f' stroke-dasharray="{dash}"' if dash else ""
        b += f'<line x1="{lx}" x2="{lx + 20}" y1="74" y2="74" stroke="{c}" stroke-width="2.4"{d}/>'
        b += text(lx + 26, 78, lbl, fill=INK, size=11.5)
        lx += 116 if "hier" in lbl else 86

    # Left panel: Iso-Token (0.1 -> 1.6B tokens)
    x0 = 60
    x1 = x0 + pw
    xmin, xmax = 0.1, 1.62
    sx = lambda v: x0 + (x1 - x0) * (v - xmin) / (xmax - xmin)
    sy = lambda v: bot - (bot - top) * (v - ymin) / (ymax - ymin)
    b += text(x0, top - 12, "Iso-token (validation loss vs. tokens seen)", fill=INK, size=13, weight=600)
    b += grid_xy(x0, x1, top, bot, xmin, xmax, [0.4, 0.8, 1.2, 1.6], ymin, ymax, yticks,
                 lambda v: f"{v:.1f}B", lambda v: f"{v:.1f}", ylabel=True)
    b += text((x0 + x1) / 2, bot + 38, "Training tokens (billions)", "middle", size=11.5)

    for key, dash in [("g1-flat", ""), ("g4-flat", ""), ("g8-flat", ""), ("g16-flat", ""),
                      ("g8-hier_bf16", "5,3"), ("g16-hier_bf16", "5,3")]:
        pts = clip_pts([(p["tokens_b"], p["val_loss"]) for p in curves[key]], xmin, xmax, ymin, ymax, sx, sy)
        b += poly(pts, COL[key], width=2.2 if not dash else 2.0, dash=dash, markers=(not dash))

    # Clean compact summary box in open upper-right whitespace of left panel
    bx, by = x0 + pw - 166, top + 12
    b += f'<rect x="{bx}" y="{by}" width="158" height="82" rx="5" fill="{SURF}" fill-opacity="0.92" stroke="{GRID}"/>'
    b += text(bx + 10, by + 17, "Val loss @ 1.57B tok", fill=INK, size=10.5, weight=600)
    for idx, (key, lbl) in enumerate([
        ("g8-hier_bf16", "g8 hier / flat   2.974 / 2.975"),
        ("g4-flat",      "g4 flat / hier   2.979 / 2.984"),
        ("g16-flat",     "g16 flat / hier  3.007 / 3.009"),
        ("g1-flat",      "g1 flat          3.036"),
    ]):
        b += text(bx + 10, by + 33 + idx * 14, lbl, fill=COL[key], size=10, weight=600)

    # Right panel: Iso-Wallclock (0 -> 150 train minutes)
    x0 = 492
    x1 = x0 + pw
    xmin, xmax = 0.0, 154.0
    sx = lambda v: x0 + (x1 - x0) * (v - xmin) / (xmax - xmin)
    b += text(x0, top - 12, "Iso-wallclock (validation loss vs. training time)", fill=INK, size=13, weight=600)
    b += grid_xy(x0, x1, top, bot, xmin, xmax, [0, 30, 60, 90, 120, 150], ymin, ymax, yticks,
                 lambda v: f"{int(v)}m", lambda v: f"{v:.1f}", ylabel=False)
    b += text((x0 + x1) / 2, bot + 38, "Pure training time on 8 nodes / 32× GH200 (minutes)", "middle", size=11.5)

    x60 = sx(60.0)
    b += f'<line x1="{x60:.1f}" x2="{x60:.1f}" y1="{top}" y2="{bot}" stroke="#d97706" stroke-width="1.2" stroke-dasharray="4,3"/>'
    b += text(x60 + 5, top + 14, "60m: g4 beats g16-flat by −0.60 nats", fill="#b45309", size=10.5, weight=600)

    for key, dash in [("g1-flat", ""), ("g4-flat", ""), ("g8-flat", ""), ("g16-flat", ""),
                      ("g8-hier_bf16", "5,3"), ("g16-hier_bf16", "5,3")]:
        pts = clip_pts([(p["train_min"], p["val_loss"]) for p in curves[key]], xmin, xmax, ymin, ymax, sx, sy)
        b += poly(pts, COL[key], width=2.2 if not dash else 2.0, dash=dash, markers=(not dash))
        last = curves[key][-1]
        if last["train_min"] <= xmax:
            b += f'<circle cx="{sx(last["train_min"]):.1f}" cy="{sy(last["val_loss"]):.1f}" r="4.2" fill="{COL[key]}" stroke="{SURF}" stroke-width="1.6"/>'

    # Non-overlapping endpoint callouts on right panel
    b += text(sx(51.0) - 6, sy(3.036) + 15, "g1 (51m)", "end", fill=COL["g1-flat"], size=10.5, weight=600)
    b += text(sx(76.6), sy(2.979) + 16, "g4 (77m)", "middle", fill=COL["g4-flat"], size=10.5, weight=600)
    b += text(sx(112.0), sy(2.974) + 16, "g8 hier (112m)", "middle", fill=COL["g8-hier_bf16"], size=10.5, weight=600)
    b += text(sx(145.8), sy(3.009) - 10, "g16 hier (146m)", "end", fill=COL["g16-hier_bf16"], size=10.5, weight=600)
    b += text(sx(150.0), sy(3.16) - 14, "g16 flat (215m →)", "end", fill=COL["g16-flat"], size=10.5, weight=600)

    b += text(24, H - 14, "FineWeb-Edu (6.8B total / 1.3B active, h=2048, 16L, seq=4096, GBS=128, 3,000 steps = 1.573B tok, real learned routing).", size=11)
    save(
        "iso_token_vs_wallclock",
        W,
        H,
        "Iso-token vs. iso-wallclock granularity inversion on 8× GH200 nodes",
        "Finer experts (g8, g4) win per token, but flat all-to-all pushes g16 to 215 min — inverting the wall-clock ranking",
        b,
    )


def chart_g16_rescue(summary, curves):
    W, H = 900, 452
    top, bot, pw = 122, 378, 376

    b = ""
    leg = [
        ("g16-flat", "g16 flat"),
        ("g16-hier_bf16", "hier_bf16"),
        ("g16-hier_fp8", "hier_fp8"),
        ("g16-hier_bf16-gl2", "hier + GTOPK=2"),
        ("g16-hier_bf16-gl1", "hier + GTOPK=1"),
        ("g16-hier_bf16-topo0.05", "soft topo λ=0.05"),
        ("g16-hier_bf16-topo0.20", "soft topo λ=0.20"),
    ]
    for i, (key, lbl) in enumerate(leg):
        row, col = divmod(i, 4)
        lx = 24 + col * 208
        ly = 72 + row * 19
        b += f'<line x1="{lx}" x2="{lx + 18}" y1="{ly}" y2="{ly}" stroke="{COL[key]}" stroke-width="2.5"/>'
        b += f'<circle cx="{lx + 9}" cy="{ly}" r="3" fill="{COL[key]}" stroke="{SURF}" stroke-width="1.2"/>'
        b += text(lx + 24, ly + 4, lbl, fill=INK, size=11.5)

    # Left panel: g16 Val Loss vs Train Minutes
    x0, x1 = 60, 60 + pw
    xmin, xmax, ymin, ymax = 0.0, 160.0, 2.90, 4.30
    sx = lambda v: x0 + (x1 - x0) * (v - xmin) / (xmax - xmin)
    sy = lambda v: bot - (bot - top) * (v - ymin) / (ymax - ymin)
    b += text(x0, top - 12, "g16 convergence vs. wall-clock time", fill=INK, size=13, weight=600)
    b += grid_xy(x0, x1, top, bot, xmin, xmax, [0, 40, 80, 120, 160], ymin, ymax,
                 [3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.2], lambda v: f"{int(v)}m", lambda v: f"{v:.1f}", ylabel=True)
    b += text((x0 + x1) / 2, bot + 38, "Pure training time (minutes)", "middle", size=11.5)

    order = [
        "g16-hier_bf16-topo0.20",
        "g16-flat",
        "g16-hier_bf16-topo0.05",
        "g16-hier_bf16",
        "g16-hier_fp8",
        "g16-hier_bf16-gl1",
        "g16-hier_bf16-gl2",
    ]
    for key in order:
        pts = clip_pts([(p["train_min"], p["val_loss"]) for p in curves[key]], xmin, xmax, ymin, ymax, sx, sy)
        b += poly(pts, COL[key], width=2.2, dash="3,3" if "topo0.20" in key else "", markers=True)

    b += text(sx(83.1), sy(3.030) + 15, "gl2 (83m, 3.030)", "end", fill=COL["g16-hier_bf16-gl2"], size=10.5, weight=600)
    b += text(sx(48.0), sy(3.27) + 14, "gl1 (3.225)", "end", fill=COL["g16-hier_bf16-gl1"], size=10.5, weight=600)
    b += text(sx(145.8), sy(3.006) + 15, "hier_fp8 (140m)", "end", fill=COL["g16-hier_fp8"], size=10.5, weight=600)
    b += text(sx(154.0), sy(3.38) - 16, "topo0.20 (collapse)", "end", fill=COL["g16-hier_bf16-topo0.20"], size=10.5, weight=600)
    b += text(sx(156.0), sy(3.16) - 12, "g16 flat (215m →)", "end", fill=COL["g16-flat"], size=10.5, weight=600)

    # Right panel: Pareto frontier at 3,000 steps (Final Val Loss vs Total Train Min)
    x0, x1 = 492, 492 + pw
    xmin, xmax, ymin, ymax = 40.0, 232.0, 2.94, 3.30
    sx = lambda v: x0 + (x1 - x0) * (v - xmin) / (xmax - xmin)
    sy = lambda v: bot - (bot - top) * (v - ymin) / (ymax - ymin)
    b += text(x0, top - 12, "Speed–quality Pareto frontier (1.573B tokens)", fill=INK, size=13, weight=600)
    b += grid_xy(x0, x1, top, bot, xmin, xmax, [50, 100, 150, 200], ymin, ymax,
                 [2.95, 3.00, 3.05, 3.10, 3.15, 3.20, 3.25, 3.30], lambda v: f"{int(v)}m", lambda v: f"{v:.2f}", ylabel=True)
    b += text((x0 + x1) / 2, bot + 38, "Total training time for 3,000 steps (minutes; lower = faster)", "middle", size=11.5)

    pf = [
        (float(summary[k]["train_min"]), float(summary[k]["final_val_loss"]))
        for k in ["g1-flat", "g4-flat", "g8-hier_bf16"]
    ]
    b += poly([(sx(t), sy(v)) for t, v in pf], "#94a3b8", width=1.6, dash="4,3")

    refs = [
        ("g1-flat", "g1", 8, 4, "start"),
        ("g4-flat", "g4", 0, 15, "middle"),
        ("g8-hier_bf16", "g8 hier", 0, 15, "middle"),
        ("g8-hier_bf16-gl1", "g8 gl1", 0, 15, "middle"),
    ]
    for key, lbl, dx, dy, anc in refs:
        t = float(summary[key]["train_min"])
        v = float(summary[key]["final_val_loss"])
        px, py = sx(t), sy(v)
        b += f'<rect x="{px - 4:.1f}" y="{py - 4:.1f}" width="8" height="8" rx="1.5" fill="{COL[key]}" stroke="{SURF}" stroke-width="1.3"/>'
        b += text(px + dx, py + dy, lbl, anc, fill=INK2, size=10.5, weight=500)

    # Arrow from g16-flat -> g16-gl2 drawn behind dots
    x_f, y_f = sx(float(summary["g16-flat"]["train_min"])), sy(float(summary["g16-flat"]["final_val_loss"]))
    x_g, y_g = sx(float(summary["g16-hier_bf16-gl2"]["train_min"])), sy(float(summary["g16-hier_bf16-gl2"]["final_val_loss"]))
    b += f'<line x1="{x_f - 7:.1f}" y1="{y_f - 1:.1f}" x2="{x_g + 8:.1f}" y2="{y_g + 2:.1f}" stroke="#e07b24" stroke-width="1.4" stroke-dasharray="3,2"/>'
    b += text(sx(148.0), sy(3.058), "2.59× faster (+0.024 nats)", "middle", fill="#c25e0a", size=10.5, weight=600)

    g16_pts = [
        ("g16-flat", "g16 flat (215m)", 6, -12, "end"),
        ("g16-hier_bf16", "hier_bf16 (146m)", -4, -12, "end"),
        ("g16-hier_fp8", "hier_fp8 (140m)", 2, 16, "start"),
        ("g16-hier_bf16-gl2", "g16 gl2 (83m)", 0, -11, "middle"),
        ("g16-hier_bf16-gl1", "g16 gl1", 9, 4, "start"),
        ("g16-hier_bf16-topo0.05", "topo0.05 (119m)", 9, 4, "start"),
    ]
    for key, lbl, dx, dy, anc in g16_pts:
        t = float(summary[key]["train_min"])
        v = float(summary[key]["final_val_loss"])
        px, py = sx(t), sy(v)
        b += f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.2" fill="{COL[key]}" stroke="{SURF}" stroke-width="1.6"/>'
        b += text(px + dx, py + dy, lbl, anc, fill=COL[key], size=10.5, weight=600)

    b += text(24, H - 14, "Squares = coarser baselines (g1/g4/g8); circles = g16 arms. Dashed grey line = overall Pareto frontier. topo0.20 cancelled at step 1900 (val 3.304).", size=11)
    save(
        "g16_systems_rescue",
        W,
        H,
        "Hierarchical dispatch + GTOPK=2 rescues g16 speed without GTOPK=1's quality collapse",
        "Left: g16 wall-clock learning curves · Right: final loss vs. total training time at 1.573B tokens",
        b,
    )


def chart_locality_balance(summary, curves):
    W, H = 900, 424
    top, bot, pw = 112, 354, 376

    b = ""
    leg = [
        ("g16-hier_bf16", "g16 hier (unrestricted)"),
        ("g16-hier_bf16-gl2", "g16 GTOPK=2"),
        ("g16-hier_bf16-gl1", "g16 GTOPK=1"),
        ("g16-hier_bf16-topo0.05", "soft topo λ=0.05"),
        ("g16-hier_bf16-topo0.20", "soft topo λ=0.20"),
    ]
    lx = 24
    for key, lbl in leg:
        b += f'<line x1="{lx}" x2="{lx + 18}" y1="74" y2="74" stroke="{COL[key]}" stroke-width="2.4"/>'
        b += text(lx + 24, 78, lbl, fill=INK, size=11.5)
        lx += 165 if "unrestricted" in lbl else 142

    keys = [
        "g16-hier_bf16",
        "g16-hier_bf16-gl2",
        "g16-hier_bf16-gl1",
        "g16-hier_bf16-topo0.05",
        "g16-hier_bf16-topo0.20",
    ]

    # Left panel: topo_unique_nodes vs step
    x0, x1 = 60, 60 + pw
    xmin, xmax, ymin, ymax = 0, 3000, 0.5, 8.0
    sx = lambda v: x0 + (x1 - x0) * (v - xmin) / (xmax - xmin)
    sy = lambda v: bot - (bot - top) * (v - ymin) / (ymax - ymin)
    b += text(x0, top - 12, "Mean unique destination nodes per token", fill=INK, size=13, weight=600)
    b += grid_xy(x0, x1, top, bot, xmin, xmax, [0, 600, 1200, 1800, 2400, 3000], ymin, ymax,
                 [1, 2, 4, 6, 8], lambda v: f"{v}", lambda v: f"{int(v)}", ylabel=True)
    b += text((x0 + x1) / 2, bot + 38, "Training step", "middle", size=11.5)

    for key in keys:
        pts = clip_pts([(p["step"], p["topo"]) for p in curves[key]], xmin, xmax, ymin, ymax, sx, sy)
        b += poly(pts, COL[key], width=2.2, markers=True)
    b += text(sx(3000) - 4, sy(7.19) - 9, "7.19 (unrestricted)", "end", fill=COL["g16-hier_bf16"], size=10.5, weight=600)
    b += text(sx(3000) - 4, sy(2.00) - 9, "2.00 (GTOPK=2)", "end", fill=COL["g16-hier_bf16-gl2"], size=10.5, weight=600)
    b += text(sx(3000) - 4, sy(1.76) + 15, "1.76 (λ=0.05, from 6.88)", "end", fill=COL["g16-hier_bf16-topo0.05"], size=10.5, weight=600)
    b += text(sx(1800), sy(1.01) - 10, "1.01 (λ=0.20)", "end", fill=COL["g16-hier_bf16-topo0.20"], size=10.5, weight=600)

    # Right panel: load_balancing_loss vs step
    x0, x1 = 492, 492 + pw
    xmin, xmax, ymin, ymax = 0, 3000, 0.5, 8.0
    sx = lambda v: x0 + (x1 - x0) * (v - xmin) / (xmax - xmin)
    sy = lambda v: bot - (bot - top) * (v - ymin) / (ymax - ymin)
    b += text(x0, top - 12, "Load-balancing loss (1.0 = uniform; 8.0 = 1-node collapse)", fill=INK, size=13, weight=600)
    b += grid_xy(x0, x1, top, bot, xmin, xmax, [0, 600, 1200, 1800, 2400, 3000], ymin, ymax,
                 [1, 2, 4, 6, 8], lambda v: f"{v}", lambda v: f"{int(v)}", ylabel=False)
    b += text((x0 + x1) / 2, bot + 38, "Training step", "middle", size=11.5)

    for key in keys:
        pts = clip_pts([(p["step"], p["lbl"]) for p in curves[key]], xmin, xmax, ymin, ymax, sx, sy)
        b += poly(pts, COL[key], width=2.2, markers=True)
    b += text(sx(1800) + 6, sy(7.05) + 4, "7.05 (node collapse)", fill=COL["g16-hier_bf16-topo0.20"], size=10.5, weight=600)
    b += text(sx(3000) - 4, sy(1.86) - 9, "1.86 (λ=0.05)", "end", fill=COL["g16-hier_bf16-topo0.05"], size=10.5, weight=600)
    b += text(sx(3000) - 4, sy(1.01) - 9, "1.01–1.02 (all hard/unrestricted)", "end", fill=INK2, size=10.5, weight=600)

    b += text(24, H - 14, "Hard node-limited routing (GTOPK=1/2) decouples locality from balance (LBL=1.01); naive soft entropy regularization fights aux_loss.", size=11)
    save(
        "locality_vs_balance",
        W,
        H,
        "Soft topology regularization trades locality against load balance; hard GTOPK=2 keeps both",
        "g16 routing dynamics across 3,000 FineWeb-Edu training steps on 8 nodes (aux_loss_coeff = 0.01)",
        b,
    )


def main():
    summary, curves = load()
    chart_inversion(summary, curves)
    chart_g16_rescue(summary, curves)
    chart_locality_balance(summary, curves)
    print(f"Wrote 3 SVG charts into {OUT}/")


if __name__ == "__main__":
    main()
