# Results so far

LSAIE Track A · team status · 1 Dec 2026 · deadline 20 Dec

Same content as `docs/results.html`. Items marked *(Darius)* were done by Darius. The charts are drawn from `results/train.csv` by `python3 bench/plot.py`.

**Question:** how small can MoE experts get before the network slows training down? We train models with the same work per token but finer experts (g1 to g16) on 1 to 8 Clariden nodes, measure where speed drops, and test which optimisations recover it.

All training numbers are tokens/s per GPU: hidden size 2048, 16 layers, sequence 4096, 15 steps on synthetic data, mean of the last 5. Every number is a single run unless stated.

## Progress

| Status | Item | Notes |
|---|---|---|
| done | Setup on Clariden | repo, containers, Megatron-LM, benchmark scripts |
| done | Network on 1 and 2 nodes | 262 and 40 GB/s |
| done | Training baseline sweep | dense and g2–g16 on 1–8 nodes |
| done | First serving run | Qwen3-30B-A3B, 1,922 tokens/s per GPU |
| done | Prediction of the cliff | `theory/roofline.py`, now with measured bandwidth for all node counts |
| done | Plain-language explainer | `docs/explainer.md` |
| done | Sweep with grouped GEMM | large gain on one node, almost none across nodes |
| done | Network on 4 and 8 nodes *(Darius)* | 24.3 and 18.2 GB/s; earlier attempts timed out |
| done | g1 runs *(Darius)* | g1 trains on 1 and 2 nodes; jobs no longer pick up the host's conda Python |
| done | Training tricks one at a time *(Darius)* | 113 runs, 110 finished, 3 crashed |
| in progress | Tricks combined *(Darius)* | measured on 2 nodes only |
| in progress | Two-stage token exchange *(Darius)* | `proto/hier_a2a`: g16 on 2 and 4 nodes 1.7–1.9× faster than grouped GEMM alone; g4, g8 and 8 nodes queued |
| to do | Serving tricks one at a time | only the baseline exists; `serve.sbatch` now stops if the server crashes *(Darius)* |
| to do | Headline run | `big` model defined (~40B parameters) *(Darius)*; only a 4-layer test on one node: 34,570 tokens/s per GPU at 264 TFLOP/s |
| to do | Report | `report.md` |

## Network

All-to-all bandwidth per GPU with 256 MB messages. The 1-node figure was the same in five runs; 4 and 8 nodes are one run each *(Darius)*.

| Nodes | GPUs | Bandwidth | vs 1 node |
|---|---|---|---|
| 1 | 4 | 262 GB/s | – |
| 2 | 8 | 40.2 GB/s | 6.5× slower |
| 4 | 16 | 24.3 GB/s | 11× slower |
| 8 | 32 | 18.2 GB/s | 14× slower |

On 2 nodes about 4/7 of each GPU's traffic crosses nodes: 40 × 4/7 ≈ 23 GB/s, close to the 25 GB/s network card rating. The cross-node rate per GPU falls to about 19 GB/s on 4 nodes and 16 GB/s on 8. The simple model had estimated 31 and 28 GB/s in total, so it is too optimistic beyond 2 nodes.

## Prediction

The network stays hidden while the expert width is at least d* = GPU speed ÷ (2 × bandwidth). With 300 TFLOP/s and measured bandwidth:

| Nodes | Bandwidth | d* | g1 · 8192 | g2 · 4096 | g4 · 2048 | g8 · 1024 | g16 · 512 |
|---|---|---|---|---|---|---|---|
| 1 | 262 GB/s | 571 | hidden | hidden | hidden | hidden | waits |
| 2 | 40.2 GB/s | 3,731 | hidden | hidden | waits | waits | waits |
| 4 | 24.3 GB/s | 6,173 | hidden | waits | waits | waits | waits |
| 8 | 18.2 GB/s | 8,242 | waits | waits | waits | waits | waits |

- The 2-node measurements agree: with grouped GEMM, going from 1 to 2 nodes costs g1 2% and g2 9% (predicted hidden), but g4 26%, g8 42% and g16 57% (predicted to wait).
- The table is pessimistic for our runs: it assumes 300 TFLOP/s and the MoE models reach 135–200. That is why g2 on 4 nodes loses only 13% although the table says it waits.

## Training baseline (no optimisations)

| Model | 1 node | 2 nodes | 4 nodes | 8 nodes |
|---|---|---|---|---|
| dense | 41,374 | 39,453 | 27,925 | 34,149 |
| g1 | 22,228 | 27,045 | – | – |
| g2 | 21,080 | 23,024 | 21,351 | – |
| g4 | 15,843 | 16,379 | 15,122 | 11,519 |
| g8 | 10,504 | 12,585 | 8,844 | 6,618 |
| g16 | 6,122 | 7,237 | 4,225 | 3,995 |

g1 and g2 stop early because they have fewer experts than there are GPUs on 4 or 8 nodes. Finer experts are slower even on one node, because each GPU computes its experts one after another.

## Grouped GEMM

Grouped GEMM computes all of a GPU's experts as one job.

![Training speed per GPU on 1 to 8 nodes, without optimisations and with grouped GEMM](img/grouped_gemm.svg)

| Model | 1 node | 2 nodes | 4 nodes | 8 nodes | 1-node gain over baseline |
|---|---|---|---|---|---|
| g1 | 25,959 | 25,489 | – | – | 1.2× |
| g2 | 24,877 | 22,640 | 21,556 | – | 1.2× |
| g4 | 23,437 | 17,460 | 14,880 | 11,026 | 1.5× |
| g8 | 21,605 | 12,554 | 8,708 | 7,187 | 2.1× |
| g16 | 17,610 | 7,645 | 4,720 | 4,166 | 2.9× |

- On one node it is a large win for fine experts. A gap remains: g16 is still 32% slower than g1.
- Across nodes it gives almost nothing: within about 12% of the baseline for every model. The GPUs are waiting for tokens, so computing faster does not help.
- The network cliff is now visible: from 1 to 8 nodes g4 loses 53%, g8 67%, g16 76%.

## Training tricks, one at a time *(Darius)*

Change in speed when one trick is added to grouped GEMM, same model and node count. The first column is grouped GEMM alone in tokens/s/GPU. "crash" means the run failed; "–" means not run.

![Change in speed for each trick added to grouped GEMM, per model and node count](img/levers.svg)

**1 node**

| Model | grouped GEMM | fusion | overlap_a2a | fp8 | distopt | recompute | grouplimit |
|---|---|---|---|---|---|---|---|
| g1 | 25,959 | +5% | −20% | −5% | −4% | −6% | – |
| g2 | 24,877 | +7% | −7% | −10% | −4% | −6% | – |
| g4 | 23,437 | +2% | −5% | −15% | 0% | −9% | – |
| g8 | 21,605 | +3% | −11% | −26% | −4% | −3% | – |
| g16 | 17,610 | +5% | −8% | −31% | −4% | −6% | – |

**2 nodes**

| Model | grouped GEMM | fusion | overlap_a2a | fp8 | distopt | recompute | grouplimit |
|---|---|---|---|---|---|---|---|
| g1 | 25,489 | +6% | crash | −8% | +4% | −5% | −4% |
| g2 | 22,640 | +7% | +3% | −11% | −1% | −4% | −3% |
| g4 | 17,460 | +4% | +20% | +6% | +8% | +9% | +8% |
| g8 | 12,554 | +5% | +28% | +1% | +3% | +1% | +1% |
| g16 | 7,645 | +2% | +13% | −3% | −1% | −1% | 0% |

**4 nodes**

| Model | grouped GEMM | fusion | overlap_a2a | fp8 | distopt | recompute | grouplimit |
|---|---|---|---|---|---|---|---|
| g2 | 21,556 | +3% | crash | −9% | −2% | −5% | −5% |
| g4 | 14,880 | +2% | +16% | −10% | −19% | −2% | −3% |
| g8 | 8,708 | 0% | +10% | +1% | +3% | +3% | −4% |
| g16 | 4,720 | +9% | +22% | +5% | −1% | +8% | +5% |

**8 nodes**

| Model | grouped GEMM | fusion | overlap_a2a | fp8 | distopt | recompute | grouplimit |
|---|---|---|---|---|---|---|---|
| g4 | 11,026 | +3% | crash | +1% | 0% | −1% | 0% |
| g8 | 7,187 | 0% | +5% | −4% | −2% | −2% | 0% |
| g16 | 4,166 | −5% | +3% | −2% | −3% | −4% | −7% |

Noise: repeated runs differ by 1–4% on one or two nodes, but two identical dense runs differed by 24% on 4 nodes and 12% on 8 nodes, so small differences there are noise.

- **Comm overlap (`overlap_a2a`) is the only trick that clearly helps across nodes.** It was faster in all 9 multi-node runs that finished. On one node it costs 5–20%.
- **Comm overlap crashes when each GPU holds exactly one expert** (g1 on 2 nodes, g2 on 4, g4 on 8) with a Transformer Engine grouped-GEMM assertion, with or without delayed weight gradients. Not fixed yet.
- **Fusion is a small, steady gain**: +2% to +7% on one and two nodes, no clear effect on 4 and 8.
- **FP8 makes the MoE models slower on one node**, with no pattern across nodes. It speeds up the dense model (+8% on one node).
- **Distributed optimizer, recompute and group-limited routing show no consistent gain.** Recompute costs 3–9% on one node.

### Tricks combined, 2 nodes *(Darius)*

![Speed on 2 nodes with grouped GEMM, comm overlap and fusion, against the 1-node speed](img/combined.svg)

| Model | grouped GEMM | + overlap | + fusion + overlap | vs grouped GEMM |
|---|---|---|---|---|
| g2 | 22,640 | 23,306 | 19,464 | −14% |
| g4 | 17,460 | 21,019 | 21,460 | +23% |
| g8 | 12,554 | 16,119 | 15,189 | +21% |
| g16 | 7,645 | 8,634 | 8,946 | +17% |

Fusion on top of overlap does not add up: slightly better for g4 and g16, worse for g8, clearly worse for g2. The best 2-node g4 run reaches 92% of its 1-node speed; the best g16 run is still half of its 1-node speed.

Overlap without delayed weight gradients (`overlap_a2a_nodw`) was tried twice: g8 on 2 nodes 15,496 (+23%), g4 on 4 nodes 13,976 (−6%, where normal overlap gave +16%).

## Two-stage token exchange *(Darius)*

The normal exchange sends a separate copy of a token over the network for every expert it goes to. With g16 a token goes to 16 experts, and on 4 nodes several of them usually sit on the same remote node, so the same token crosses the slow network several times. The two-stage exchange (`proto/hier_a2a`) sends each token at most once to each remote node over Slingshot; that node then copies it to its own GPUs over NVLink, which is about 6× faster. Results travel back the same way, summed inside the node before crossing the network. It replaces Megatron's token dispatcher at run time; the Megatron checkout is not changed.

Correctness: on a small test the outputs and gradients match the normal exchange to rounding error (relative 1e-7 in FP32).

**Inside Megatron**, g16 with grouped GEMM, same settings as the sweep (one run each, 29 Nov):

| Nodes | grouped GEMM | + comm overlap (best stock trick) | two-stage exchange | vs grouped GEMM |
|---|---|---|---|---|
| 2 | 7,645 | 8,634 | 13,267 | 1.74× |
| 4 | 4,720 | 5,766 | 9,128 | 1.93× |

The loss after 15 steps is the same as with the normal exchange (8.73 against 8.72). On 2 nodes g16 now reaches 75% of its 1-node speed, against 51% with comm overlap and fusion.

**Exchange alone** (`bench_hier.py`, one MoE layer, 4,096 tokens per GPU, forward and backward), speed-up over the normal exchange:

| Model | 2 nodes | 4 nodes | 2 nodes, group-limited | 4 nodes, group-limited |
|---|---|---|---|---|
| g4 | 1.11× | 1.04× | 1.37× | 1.68× |
| g8 | 1.71× | 1.50× | 2.20× | 2.77× |
| g16 | 2.57× | 2.29× | 3.32× | 4.45× |

- The gain grows with granularity: the more experts per token, the more duplicate copies there are to remove. For g16 on 4 nodes the data each GPU sends across nodes drops from 192 MB to 48 MB.
- Group-limited routing (each token uses experts on one node only) helps much more here than in the normal exchange, where it gave nothing: it cuts cross-node data to 12 MB.
- FP8 for the cross-node stage adds 0–6% on top (forward and backward).

Queued (4 Dec): g4, g8 and g16 on 2, 4 and 8 nodes, alone and with group-limited routing; FP8 on 4 and 8 nodes; the `big` model on 4 and 8 nodes; together with comm overlap and with fusion; the exchange-only benchmark on 8 nodes.

## Serving

Qwen3-30B-A3B, 1 node, TP=4, no optimisations, 512 requests at once (1024 tokens in, 512 out): 1,922 output tokens/s per GPU, median time to first token 3.3 s, median time per following token 50 ms. No serving tricks measured yet.

## Next steps

Queued on 4 Dec *(Darius)*: the full `big` model on 4 and 8 nodes with each trick, combined tricks on 4 and 8 nodes, repeats of the noisy 4- and 8-node runs, and the two-stage exchange on 8 nodes.

1. Pick the headline trick set from those results; try the two-stage exchange on `big`.
2. Fix or work around the overlap crash; it blocks g4 on 8 nodes.
3. Serving: see `docs/serving.md`.
4. `report.md`.

Raw logs are in `results/logs`, all 171 training runs in `results/train.csv`, serving in `results/serve.csv`.
