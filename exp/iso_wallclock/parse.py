#!/usr/bin/env python3
"""Parse exp/iso_wallclock/logs/exp-41594*.out into summary and curve CSVs."""
import csv
import datetime
import glob
import os
import re
import statistics as st

LOGS = sorted(glob.glob("exp/iso_wallclock/logs/exp-41594*.out"))
OUT_SUMMARY = "exp/iso_wallclock/results_summary.csv"
OUT_CURVES = "exp/iso_wallclock/results_curves.csv"
BUDGETS = [30, 45, 60, 75, 90, 120]

IT_RE = re.compile(
    r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\] iteration\s+(\d+)/\s*(\d+).*?"
    r"elapsed time per iteration \(ms\):\s*([0-9.]+).*?"
    r"TFLOP/s/GPU\):\s*([0-9.]+).*?"
    r"lm loss:\s*([0-9.E+-]+).*?"
    r"load_balancing_loss:\s*([0-9.E+-]+).*?"
    r"topo_unique_nodes:\s*([0-9.E+-]+)"
)
VAL_RE = re.compile(
    r"validation loss at iteration\s+(\d+).*?"
    r"lm loss value:\s*([0-9.E+-]+).*?"
    r"lm loss PPL:\s*([0-9.E+-]+)"
)


def interp_val(pts, budget):
    if not pts or budget < pts[0][0]:
        return ""
    if budget >= pts[-1][0]:
        return f"{pts[-1][1]:.4f}*"
    for i in range(len(pts) - 1):
        t0, v0 = pts[i]
        t1, v1 = pts[i + 1]
        if t0 <= budget <= t1:
            alpha = (budget - t0) / (t1 - t0) if t1 > t0 else 0.0
            return f"{v0 + alpha * (v1 - v0):.4f}"
    return ""


def parse_log(path):
    jid = re.search(r"exp-(\d+)\.out", path).group(1)
    txt = open(path, errors="ignore").read()
    hdr = dict(re.findall(r"(\w+)=([^\s]+)", re.search(r"ISO_EXP (.*)", txt).group(1)))

    iters = []
    for m in IT_RE.finditer(txt):
        ts = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
        iters.append(
            {
                "ts": ts,
                "step": int(m.group(2)),
                "target": int(m.group(3)),
                "ms": float(m.group(4)),
                "tf": float(m.group(5)),
                "lm": float(m.group(6)),
                "lbl": float(m.group(7)),
                "topo": float(m.group(8)),
            }
        )
    vals = [
        (int(m.group(1)), float(m.group(2)), float(m.group(3)))
        for m in VAL_RE.finditer(txt)
    ]

    t0 = iters[0]["ts"] - datetime.timedelta(milliseconds=iters[0]["ms"] * iters[0]["step"])
    cum_min = {}
    wall_min = {}
    it_by_step = {}
    acc_s = 0.0
    prev_step = 0
    for it in iters:
        acc_s += (it["step"] - prev_step) * it["ms"] / 1000.0
        cum_min[it["step"]] = acc_s / 60.0
        wall_min[it["step"]] = (it["ts"] - t0).total_seconds() / 60.0
        it_by_step[it["step"]] = it
        prev_step = it["step"]

    name = f"{hdr['model']}-{hdr['dispatch']}"
    if "grouplimit" in hdr["lever"]:
        name += f"-gl{hdr['gtopk']}"
    if float(hdr["topo_coeff"]) > 0:
        name += f"-topo{hdr['topo_coeff']}"

    ss = [it for it in iters if it["step"] >= 200] or iters
    med_ms = st.median(it["ms"] for it in ss)
    med_tf = st.median(it["tf"] for it in ss)
    gbs = int(hdr["gbs"])
    seq = int(hdr["seq"])
    gpus = int(hdr["gpus"])
    tok_s_gpu = (gbs * seq) / (med_ms / 1000.0) / gpus

    final_step = iters[-1]["step"]
    target = iters[-1]["target"]
    status = "ok" if final_step >= target else "cancelled"
    v_step, v_loss, v_ppl = vals[-1]
    pts = [(cum_min[s], vl) for s, vl, _ in vals if s in cum_min]

    summary = {
        "job_id": jid,
        "run": name,
        "model": hdr["model"],
        "dispatch": hdr["dispatch"],
        "lever": hdr["lever"],
        "gtopk": hdr["gtopk"],
        "topo_coeff": hdr["topo_coeff"],
        "ep": hdr["ep"],
        "status": status,
        "final_step": final_step,
        "tokens_b": f"{final_step * gbs * seq / 1e9:.4f}",
        "train_min": f"{cum_min[final_step]:.2f}",
        "wall_min": f"{wall_min[final_step]:.2f}",
        "med_ms_iter": f"{med_ms:.1f}",
        "med_tflops": f"{med_tf:.1f}",
        "tok_s_gpu": round(tok_s_gpu),
        "final_val_step": v_step,
        "final_val_loss": f"{v_loss:.4f}",
        "final_val_ppl": f"{v_ppl:.2f}",
        "final_lbl": f"{iters[-1]['lbl']:.3f}",
        "init_topo_nodes": f"{iters[0]['topo']:.3f}",
        "final_topo_nodes": f"{iters[-1]['topo']:.3f}",
    }
    for b in BUDGETS:
        summary[f"val_{b}m"] = interp_val(pts, b)

    curves = []
    for s, vl, vp in vals:
        if s not in it_by_step:
            continue
        it = it_by_step[s]
        curves.append(
            {
                "job_id": jid,
                "run": name,
                "step": s,
                "tokens_m": f"{s * gbs * seq / 1e6:.2f}",
                "train_min": f"{cum_min[s]:.2f}",
                "wall_min": f"{wall_min[s]:.2f}",
                "val_loss": f"{vl:.4f}",
                "val_ppl": f"{vp:.2f}",
                "ms_iter": f"{it['ms']:.1f}",
                "tflops": f"{it['tf']:.1f}",
                "lbl": f"{it['lbl']:.4f}",
                "topo_unique_nodes": f"{it['topo']:.4f}",
            }
        )
    return summary, curves


def main():
    summaries, all_curves = [], []
    for p in LOGS:
        s, c = parse_log(p)
        summaries.append(s)
        all_curves.extend(c)

    os.makedirs(os.path.dirname(OUT_SUMMARY), exist_ok=True)
    with open(OUT_SUMMARY, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        w.writeheader()
        w.writerows(summaries)
    with open(OUT_CURVES, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_curves[0].keys()))
        w.writeheader()
        w.writerows(all_curves)
    print(f"Wrote {len(summaries)} runs -> {OUT_SUMMARY}, {len(all_curves)} eval rows -> {OUT_CURVES}")


if __name__ == "__main__":
    main()
