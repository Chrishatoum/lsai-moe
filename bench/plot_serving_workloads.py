"""Regenerate the workload figures with python -m bench.plot_serving_workloads."""
import csv
import re
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

from bench.parse import header
from bench.serve.latency.report import metric
from bench.serve.spec.graph_report import LOADS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"
IMG = ROOT / "docs/img"
COLORS = ["#197477", "#aa4f26"]
MODELS = ["Qwen3", "Mixtral"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "svg.hashsalt": "serving-workloads",
                     "font.size": 10, "legend.frameon": False})


def rows(name):
    with (DATA / name).open() as f:
        return list(csv.DictReader(f))


def panels(labels):
    fig, axes = plt.subplots(1, len(labels), figsize=(4.4 * len(labels), 3.6),
                             layout="constrained")
    for ax, label in zip(axes, labels):
        ax.set_title(label, loc="left", fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    return fig, axes


def save(fig, name):
    path = IMG / f"workload_{name}.svg"
    fig.savefig(path, metadata={"Date": None})
    # Matplotlib leaves trailing spaces in multiline SVG paths.
    path.write_text("".join(line.rstrip() + "\n" for line in path.read_text().splitlines()))
    plt.close(fig)


def prefix():
    fig, axes = panels(["Generated tokens/s/GPU", "p99 time to first token (s)"])
    groups = []
    for file in ["prefix-4091735.csv", "prefix-4091842.csv"]:
        data = rows(file)
        for workload in ["distinct", "shared"]:
            groups.append([r for r in data if r["workload"] == workload])
    for ax, field, scale in zip(axes, ["out_tok_s_gpu", "p99_ttft_ms"], [1, 1000]):
        for cache, label in enumerate(["Cache off", "Cache on"]):
            values = [mean(float(r[field]) / scale for r in group if int(r["cache"]) == cache)
                      for group in groups]
            ax.bar([x + (cache - .5) * .34 for x in range(4)], values, .34,
                   color=COLORS[cache], label=label)
        ax.set_xticks(range(4), ["Qwen3\ndistinct", "Qwen3\nshared", "Mixtral\ndistinct", "Mixtral\nshared"])
    axes[0].legend()
    save(fig, "prefix")


def latency():
    fig, axes = panels(["Generated tokens/s/GPU", "p99 time to first token (ms)",
                        "p99 time per output token (ms)"])
    for file, model, color in zip(["latency-4097323-a0.csv", "latency-4105014-a0.csv"], MODELS, COLORS):
        data = rows(file)
        rates = sorted({int(r["rate"]) for r in data})
        for ax, field in zip(axes, ["out_tok_s_gpu", "p99_ttft_ms", "p99_tpot_ms"]):
            values = [mean(float(r[field]) for r in data if int(r["rate"]) == rate) for rate in rates]
            ax.plot(rates, values, "o-", color=color, label=model)
            ax.set_xticks(rates)
            ax.set_xlabel("Offered requests/s")
    for ax, limit in zip(axes[1:], [1000, 50]):
        ax.axhline(limit, color="#555555", ls="--", label="Latency target")
    axes[1].set_yscale("log")
    axes[1].yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes[0].legend()
    axes[2].legend()
    save(fig, "latency")


def scaling():
    data = rows("tp-4106640-a0.csv")
    fig, axes = panels(["Generated tokens/s per model copy", "Generated tokens/s per active GPU"])
    for model, color in zip(MODELS, COLORS):
        valid = [r for r in data if model.lower() in r["model"].lower() and r["status"] == "ok"]
        sizes = sorted({int(r["tp"]) for r in valid})
        for ax, field in zip(axes, ["tok_s_copy", "tok_s_gpu"]):
            values = [mean(float(r[field]) for r in valid if int(r["tp"]) == tp) for tp in sizes]
            ax.plot(sizes, values, "o-", color=color, label=model)
            ax.set_xticks([1, 2, 4])
            ax.set_xlabel("GPUs per model copy")
            ax.set_ylim(bottom=0)
    axes[0].legend()
    save(fig, "tp")


def speculative():
    data = rows("spec-final.csv")
    fig, axes = panels(["Qwen3-30B-A3B", "gpt-oss-120b"])
    for ax, model in zip(axes, ["Qwen3", "gpt-oss"]):
        points = sorted((r for r in data if model in r["model"]), key=lambda r: int(r["concurrency"]))
        for method, label, color in zip(["baseline", "eagle3"], ["Baseline", "EAGLE-3"], COLORS):
            ax.plot(range(len(points)), [float(r[f"{method}_tok_s_gpu"]) for r in points],
                    "o-", color=color, label=label)
        ax.set_xticks(range(len(points)), [r["concurrency"] for r in points])
        ax.set_xlabel("Concurrent requests")
        ax.set_ylabel("Generated tokens/s/GPU")
        ax.set_ylim(bottom=0)
    axes[0].legend()
    save(fig, "spec")


def graph_sweep():
    arms = [
        ("cudagraph", "Ordinary", "#495665", "s--"),
        ("cudagraph,spec2", "2 drafts", "#6051a5", "D-"),
        ("cudagraph,spec", "5 drafts · default", COLORS[1], "o-"),
        ("cudagraph,spec,cg1024", "5 drafts · extended", COLORS[0], "^-"),
    ]
    data = {}
    for name in ("spec-graph-a-4165154-a0.csv", "spec-graph-b-4165155-a0.csv"):
        for r in rows(name):
            data[r["lever"], int(r["concurrency"]), int(r["seed"])] = r

    def values(arm, field):
        return [mean(float(data[arm, c, seed][field]) for seed in (1, 2)) for c in LOADS]

    fig, (coverage, speed) = panels(["Uniform decode steps using a graph (%)",
                                     "Generated tokens/s/GPU"])
    for arm, label, color, fmt in arms:
        speed.plot(LOADS, values(arm, "tok_s_gpu"), fmt, color=color, label=label, ms=5)
    # Show only the two five-draft arms here. The other curves coincide at 100%.
    for arm, label, color, fmt in reversed(arms[2:]):
        y = values(arm, "decode_graph_pct")
        coverage.plot(LOADS, y, fmt, color=color, label=label, ms=7 if arm.endswith("1024") else 4)
        for c, pct in zip(LOADS, y):
            if pct < 100:
                coverage.annotate(f"{pct:.1f}%", (c, pct), xytext=(0, -17),
                                  textcoords="offset points", ha="center", color=color)
    coverage.set(ylim=(0, 110), yticks=range(0, 101, 20))
    coverage.legend(loc="lower left", fontsize=9)
    speed.set_ylim(0, 3250)
    speed.legend(loc="lower right", fontsize=8.5)
    for ax in (coverage, speed):
        ax.set(xlabel="Concurrent requests", xticks=LOADS, xlim=(26, 135))
    save(fig, "graph")

    fig, axes = panels(["Median time per output token (ms)", "p99 time per output token (ms)"])
    for ax, field, top in zip(axes, ("p50_tpot_ms", "p99_tpot_ms"), (20, 34)):
        for arm, label, color, fmt in arms:
            ax.plot(LOADS, values(arm, field), fmt, color=color, label=label, ms=5)
        ax.set(xlabel="Concurrent requests", xticks=LOADS, ylim=(0, top))
        ax.legend(loc="upper left", fontsize=8.5)
    save(fig, "graph_latency")


def low_load():
    # The original sweep stores per-repeat measurements in its raw logs.
    pairs = {}
    for job in ["spec-4138453-a0", "spec-lowload-a-4145093-a0", "spec-lowload-b-4145094-a0"]:
        for path in (DATA / "logs").glob(f"serve-{job}_*.out"):
            text = path.read_text()
            h = header(text)
            if h["conc"] in ("8", "32"):
                pairs[int(h["conc"]), int(h["rep"]), h["lever"]] = (
                    metric(text, "Output token throughput (tok/s)") / int(h["gpus"]),
                    metric(text, "P50 TPOT (ms)"))
    fig, axes = panels(["Change in generated tokens/s/GPU (%)", "Change in p50 time per output token (%)"])
    for index, ax in enumerate(axes):
        ax.axhline(0, color="#555555", ls="--")
        for c, color, offset in zip([8, 32], COLORS, [-.1, .1]):
            changes = []
            for seed in range(1, 7):
                base = pairs[c, seed, "cudagraph"][index]
                eagle = pairs[c, seed, "cudagraph,spec"][index]
                changes.append(100 * (eagle / base - 1))
            ax.scatter([s + offset for s in range(1, 7)], changes, label=f"{c} requests", color=color)
        ax.set_xticks(range(1, 7))
        ax.set_xlabel("Paired repeat")
    axes[0].legend()
    save(fig, "lowload")


def paired_mean(data, metric, **match):
    pair = [r for r in data if all(r[k] == str(v) for k, v in match.items())]
    if len(pair) != 2 or {r.get("seed", r.get("rep")) for r in pair} != {"1", "2"}:
        raise ValueError(f"Expected two paired runs for {match}")
    return mean(float(r[metric]) for r in pair)


def routing():
    data = rows("routing-4180021-a0.csv") + rows("routing-4180022-a0.csv")
    policies = ["tp4", "roundrobin", "least", "hash", "bounded"]
    names = ["One TP4 copy", "Round-robin", "Least loaded", "Prefix hash", "Bounded affinity"]
    fig, axes = panels(["Output tokens/s/GPU", "Input tokens reused (%)", "p99 first token (ms)"])
    fig.set_size_inches(11.5, 3.75)
    for i, (ax, key) in enumerate(zip(axes, ["tok_s_gpu", "hit_pct", "p99_ttft_ms"])):
        ax.grid(False)
        ax.grid(axis="x", alpha=.2)
        ax.set_yticks(range(5), names if i == 0 else [""]*5)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(4.5, -.5)
        ax.axhline(.5, color="#abb7b9", lw=.8, ls="--")
        values = [[paired_mean(data, key, policy=p, pattern=w) for p in policies]
                  for w in ("uniform", "hot")]
        ax.hlines(range(5), *values, color="#a1afb6", lw=2)
        for v, label, color, marker in zip(values, ["Uniform demand", "35% on one prefix"],
                                           COLORS, ["o", "D"]):
            ax.scatter(v, range(5), label=label, color=color, marker=marker, s=46,
                       edgecolor="white", linewidth=.7, zorder=3)
        ax.margins(x=.12)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(fig, "routing")


def mixed():
    data = rows("mixed-4172890-a0.csv") + rows("mixed-4180023-a0.csv")
    fig, axes = panels(["p99 token gap (ms)", "p99 longest pause (ms)", "p99 first token (ms, log scale)"])
    fig.set_size_inches(11.5, 3.95)
    shares = [0, 5, 10, 25]
    for ax, key in zip(axes, ["p99_itl_ms", "p99_max_gap_ms", "p99_ttft_ms"]):
        for budget, color, marker in zip([2048, 8192, 32768], [*COLORS, "#5551a2"], "os^"):
            group = [r for r in data if r["budget"] == str(budget) and r["kind"] == "short"]
            means = [paired_mean(group, key, long_pct=p) for p in shares]
            spans = [abs(float(r[key])-m) for p, m in zip(shares, means)
                     for r in group if r["long_pct"] == str(p) and r["seed"] == "1"]
            ax.errorbar(shares, means, yerr=spans, fmt=marker+"-", color=color, capsize=3,
                        markersize=5, lw=1.8, elinewidth=1, label=f"{budget:,} tokens/step")
        ax.set_xticks(shares, [f"{p}%" for p in shares])
        ax.set_xlabel("Long prompts")
        ax.set_ylim(bottom=0)
    axes[2].set_yscale("log")
    axes[2].set_ylim(55, 45000)
    axes[2].set_yticks([100, 300, 1000, 3000, 10000, 30000])
    axes[2].yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, "mixed")


def fp8():
    data = rows("fp8-tp1-4172905-a0.csv") + rows("fp8-tp2-4172906-a0.csv")
    for r in data:
        if r["status"] != "ok":
            raise ValueError(r["source"])
        log = (DATA / "logs" / r["source"]).with_suffix(".server").read_text()
        # Each server log spans the warmup and measured requests.
        r["peak_sample"] = max(map(float, re.findall(r"GPU KV cache usage: ([\d.]+)%", log)))
    fig, axes = panels(["Output tokens/s/GPU", "p99 first token (s)", "Peak sampled KV use (%)"])
    fig.set_size_inches(11.5, 3.8)
    for ax, metric, scale in zip(axes, ["tok_s_gpu", "p99_ttft_ms", "peak_sample"], [1, 1000, 1]):
        for arm, color, offset in zip(["bf16", "fp8"], COLORS, [-.19, .19]):
            means = [paired_mean(data, metric, tp=tp, weights=arm)/scale for tp in (1, 2)]
            bars = ax.bar([1+offset, 2+offset], means, width=.35, color=color, label=arm.upper())
            labels = [f"{v:,.0f}" if metric == "tok_s_gpu" else f"{v:.1f}" for v in means]
            ax.bar_label(bars, labels=labels, padding=3, fontsize=9)
        ax.set_xticks([1, 2], ["TP1", "TP2"])
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.margins(y=.16)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(fig, "fp8")


if __name__ == "__main__":
    IMG.mkdir(parents=True, exist_ok=True)
    prefix()
    latency()
    scaling()
    speculative()
    graph_sweep()
    low_load()
    routing()
    mixed()
    fp8()
