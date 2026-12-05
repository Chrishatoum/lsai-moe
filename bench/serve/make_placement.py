# make_placement.py LOAD.jsonl --out results/placement/MODEL: GPU assignment of experts from a MOE_LOAD_DUMP (login node, no dependencies).
# Writes MODEL-greedy.json (balanced on half the steps, scored on the other half) and MODEL-rr.json.
import argparse
import json


def logical_loads(records):
    acc = None
    for r in records:
        load, p2l = r["load"], r["physical_to_logical"]
        if acc is None:
            acc = [[0] * (max(max(row) for row in p2l) + 1) for _ in load]
        for layer, row in enumerate(load):
            for slot, v in enumerate(row):
                acc[layer][p2l[layer][slot]] += v
    return acc


def linear(n, ranks):
    return [min(e * ranks // n, ranks - 1) for e in range(n)]


def round_robin(n, ranks):
    return [e % ranks for e in range(n)]


def greedy(load, ranks):
    """Largest load first into the lightest rank that still has a free slot, then pairwise swaps."""
    n = len(load)
    cap = [n // ranks + (1 if r < n % ranks else 0) for r in range(ranks)]
    tot, owner = [0] * ranks, [0] * n
    for e in sorted(range(n), key=lambda e: -load[e]):
        r = min((r for r in range(ranks) if cap[r]), key=lambda r: tot[r])
        owner[e], cap[r], tot[r] = r, cap[r] - 1, tot[r] + load[e]
    improved = True
    while improved:
        improved = False
        hi = max(range(ranks), key=tot.__getitem__)
        for a in (e for e in range(n) if owner[e] == hi):
            for b in (e for e in range(n) if owner[e] != hi):
                d = load[a] - load[b]
                if d > 0 and tot[owner[b]] + d < tot[hi]:
                    rb = owner[b]
                    tot[hi], tot[rb] = tot[hi] - d, tot[rb] + d
                    owner[a], owner[b] = rb, hi
                    improved = True
                    break
            if improved:
                break
    return owner


def score(loads, owners, ranks):
    mean = mx = 0.0
    for load, own in zip(loads, owners):
        tot = [0] * ranks
        for e, r in enumerate(own):
            tot[r] += load[e]
        mean += sum(tot) / ranks
        mx += max(tot)
    return mean / mx if mx else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--ranks", type=int, default=4)
    ap.add_argument("--out", required=True, help="prefix, e.g. results/placement/Qwen3-30B-A3B")
    ap.add_argument("--holdout", type=float, default=0.5, help="fraction of records kept for evaluation")
    a = ap.parse_args()
    recs = [json.loads(line) for line in open(a.dump)]
    recs = [r for r in recs if sum(map(sum, r["load"])) > 0]
    cut = max(1, int(len(recs) * (1 - a.holdout)))
    fit, test = logical_loads(recs[:cut]), logical_loads(recs[cut:] or recs[:cut])
    n = len(fit[0])
    plans = {
        "linear": [linear(n, a.ranks)] * len(fit),
        "round_robin": [round_robin(n, a.ranks)] * len(fit),
        "greedy": [greedy(layer, a.ranks) for layer in fit],
    }
    print(f"{len(recs)} records, fit on {cut}, {len(fit)} layers x {n} experts, {a.ranks} ranks")
    for name, owners in plans.items():
        print(f"{name:12s} balancedness fit={score(fit, owners, a.ranks):.4f} holdout={score(test, owners, a.ranks):.4f}")
    for name in ("greedy", "rr"):
        layers = plans["greedy"] if name == "greedy" else [round_robin(n, a.ranks)]
        json.dump({"ep_size": a.ranks, "layers": layers}, open(f"{a.out}-{name}.json", "w"))
    print(f"wrote {a.out}-greedy.json and {a.out}-rr.json")


if __name__ == "__main__":
    main()
