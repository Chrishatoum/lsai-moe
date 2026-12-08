# Results so far

LSAIE Track A · team status · 8 Dec 2026 · deadline 20 Dec

Same content as `docs/results.html` (markdown is newer as of 4–5 Dec). Items marked *(Darius)* were done by Darius. The charts are drawn from `results/train.csv` by `python3 bench/plot.py` (latest finished run per config).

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
| done | Training tricks one at a time *(Darius)* | 113 runs, 110 finished, 3 crashed; plus 11 noise repeats on 2, 4 and 8 nodes |
| done | Tricks combined *(Darius)* | `grouped_gemm,fusion,overlap_a2a` on 2, 4 and 8 nodes |
| done | Two-stage token exchange *(Darius)* | `proto/hier_a2a`: g4/g8/g16 on 2, 4 and 8 nodes (unrestricted, group-limited, FP8) and `big`; up to **3.05×** on g16 8 nodes |
| to do | Serving tricks one at a time | only the baseline exists; `serve.sbatch` now stops if the server crashes *(Darius)* |
| done | Headline runs *(Darius)* | `big` (40.5B): **5,772 tok/s/GPU (241.6 TF, 1.98×)** on 4n and **5,569 tok/s/GPU (233.2 TF, 2.39×)** on 8n; `gptoss120b` (115.8B): **5,169 tok/s/GPU (162.4 TF, 1.59×)** on 8n |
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

- The 2-node measurements agree: with grouped GEMM, going from 1 to 2 nodes costs g1 2% and g2 9% (predicted hidden), but g4 19%, g8 41% and g16 57% (predicted to wait).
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
| g4 | 23,437 | 19,021 | 14,228 | 11,520 | 1.5× |
| g8 | 21,605 | 12,669 | 8,888 | 6,744 | 2.1× |
| g16 | 17,610 | 7,619 | 4,665 | 4,136 | 2.9× |

- On one node it is a large win for fine experts. A gap remains: g16 is still 32% slower than g1.
- Across nodes it gives almost nothing: within about 12% of the baseline for every model. The GPUs are waiting for tokens, so computing faster does not help.
- The network cliff is now visible: from 1 to 8 nodes g4 loses 51%, g8 69%, g16 77%.

## Training tricks, one at a time *(Darius)*

Change in speed when one trick is added to grouped GEMM, same model and node count (latest finished run per config, matching the heatmap). The first column is grouped GEMM alone in tokens/s/GPU. "crash" means the run failed; "–" means not run.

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
| g4 | 19,021 | −5% | +11% | −3% | −1% | 0% | −1% |
| g8 | 12,669 | +4% | +27% | 0% | +2% | 0% | 0% |
| g16 | 7,619 | +2% | +13% | −3% | 0% | −1% | 0% |

**4 nodes**

| Model | grouped GEMM | fusion | overlap_a2a | fp8 | distopt | recompute | grouplimit |
|---|---|---|---|---|---|---|---|
| g2 | 21,556 | +3% | crash | −9% | −2% | −5% | −5% |
| g4 | 14,228 | +7% | +18% | −6% | −15% | +2% | +2% |
| g8 | 8,888 | −2% | +19% | −1% | 0% | +1% | −6% |
| g16 | 4,665 | +10% | +8% | +6% | 0% | +10% | +6% |

**8 nodes**

| Model | grouped GEMM | fusion | overlap_a2a | fp8 | distopt | recompute | grouplimit |
|---|---|---|---|---|---|---|---|
| g4 | 11,520 | −2% | crash | −3% | −5% | −6% | −4% |
| g8 | 6,744 | +6% | +13% | +2% | +5% | +5% | +7% |
| g16 | 4,136 | −4% | +2% | −2% | −3% | −4% | −6% |

Noise (verified by 11 repeats on 5 Dec): repeated `grouped_gemm` runs differ by 0.3–1.2% on g16, 0.9–6.6% on g8, and 4.5–8.9% on g4 (earlier g4 2-node was 17,460 vs 19,021 on repeat, which explains the apparent +6–9% on other levers there). Repeated `overlap_a2a` runs spread by 1.3–2.9% except on 4-node g8 (9,546 vs 10,592, 11%) and 4-node g16 (5,766 vs 5,033, 15%).

- **Comm overlap (`overlap_a2a`) is the only stock trick that clearly helps across nodes.** It was faster in all 9 multi-node runs that finished. On one node it costs 5–20%.
- **Comm overlap crashes when each GPU holds exactly one expert** (g1 on 2 nodes, g2 on 4, g4 on 8) with a Transformer Engine grouped-GEMM assertion (`CanonicalizeGemmInput`), with or without grouped GEMM or delayed weight gradients.
- **Fusion is a small gain on 1–2 nodes** (+2% to +7%, except noisy g4 2n), mixed on 4 and 8.
- **FP8 makes the MoE models slower on one node**, with no pattern across nodes. It speeds up the dense model (+8% on one node).
- **Distributed optimizer, recompute and group-limited routing show no consistent gain** with the flat exchange. Recompute costs 3–9% on one node.

### Tricks combined, 2, 4 and 8 nodes *(Darius)*

![Speed on 2 nodes with grouped GEMM, comm overlap and fusion, against the 1-node speed](img/combined.svg)

| Nodes | Model | grouped GEMM | + overlap | + fusion + overlap | vs grouped GEMM | share of 1-node |
|---|---|---|---|---|---|---|
| 2 | g2 | 22,640 | 23,306 | 19,464 | −14% | 78% |
| 2 | g4 | 19,021 | 21,019 | 21,460 | +13% | 92% |
| 2 | g8 | 12,669 | 16,119 | 15,189 | +20% | 70% |
| 2 | g16 | 7,619 | 8,634 | 8,946 | +17% | 51% |
| 4 | g4 | 14,228 | 16,721 | 17,398 | +22% | 74% |
| 4 | g8 | 8,888 | 10,592 | 10,765 | +21% | 50% |
| 4 | g16 | 4,665 | 5,033 | 5,657 | +21% | 32% |
| 8 | g8 | 6,744 | 7,623 | 7,322 | +9% | 34% |
| 8 | g16 | 4,136 | 4,239 | 4,273 | +3% | 24% |

Fusion on top of overlap adds a few percent on 4 nodes, is mixed on 2 and 8 nodes, and hurts g2 on 2 nodes. On 8 nodes, stock levers barely move g16 (4,273 vs 4,136, still 24% of its 1-node speed).

Overlap without delayed weight gradients (`overlap_a2a_nodw`) was tried twice: g8 on 2 nodes 15,496 (+22%), g4 on 4 nodes 13,976 (−2%).

## Two-stage token exchange *(Darius)*

The normal exchange sends a separate copy of a token over the network for every expert it goes to. With g16 a token goes to 16 experts, and on 4 nodes several of them usually sit on the same remote node, so the same token crosses the slow network several times. The two-stage exchange (`proto/hier_a2a`) sends each token at most once to each remote node over Slingshot; that node then copies it to its own GPUs over NVLink, which is about 6× faster. Results travel back the same way, summed inside the node before crossing the network. It replaces Megatron's token dispatcher at run time; the Megatron checkout is not changed.

Correctness: outputs and gradients match the normal exchange to rounding error (relative 1e-7 in FP32) on 2, 4 and 8 nodes, unrestricted and with `GTOPK=1`.

**Inside Megatron**, `grouped_gemm`, same settings as the sweep (5 Dec runs; losses at step 15 match flat runs at 8.71–8.75):

![Flat grouped GEMM vs best stock levers vs two-stage hierarchical exchange on 2, 4 and 8 nodes](img/hier_a2a.svg)

| Nodes | Model | Flat `gg` | `hier_bf16` | `hier_fp8` | `hier_bf16 + grouplimit` | Best vs flat `gg` | Share of 1-node |
|---|---|---|---|---|---|---|---|
| 2 | g4 | 19,021 | 16,890 (0.89×) | – | 17,827 (0.94×) | 0.94× | 76% |
| 2 | g8 | 12,669 | 14,158 (1.12×) | – | 16,198 (1.28×) | 1.28× | 75% |
| 2 | g16 | 7,619 | 13,321 (1.75×) | – | 14,811 (1.94×) | **1.94×** | 84% |
| 4 | g4 | 14,228 | 13,271 (0.93×) | – | 16,950 (1.19×) | 1.19× | 72% |
| 4 | g8 | 8,888 | 11,211 (1.26×) | – | 15,925 (1.79×) | 1.79× | 74% |
| 4 | g16 | 4,665 | 9,724 (2.08×) | 9,950 (2.13×) | 12,914 (2.77×) | **2.77×** | 73% |
| 8 | g4 | 11,520 | 10,426 (0.91×) | – | 15,120 (1.31×) | 1.31× | 65% |
| 8 | g8 | 6,744 | 7,701 (1.14×) | – | 14,676 (2.18×) | 2.18× | 68% |
| 8 | g16 | 4,136 | 6,337 (1.53×) | 6,926 (1.67×) | **12,623 (3.05×)** | **3.05×** | **72%** |

- **Without group-limited routing:** `hier_bf16` beats flat `gg` whenever `k` is large enough that duplicate node copies exist (`g8` 1.12–1.26×, `g16` 1.53–2.08×), and trails by 7–11% on `g4` where few tokens hit multiple experts on the same remote node. Adding FP8 on the cross-node dispatch stage (`hier_fp8`) lifts g16 to **2.13×** on 4 nodes and **1.67×** on 8 nodes.
- **With group-limited routing (`grouplimit`, `GTOPK=1`):** where `grouplimit` gave nothing on the flat dispatcher, pairing it with two-stage deduplication removes nearly all Slingshot traffic — lifting **every** model on 4 and 8 nodes and taking g16 on 8 nodes from 4,136 to **12,623 tok/s/GPU (3.05×)**, recovering **72% of 1-node speed** (vs 24% for stock levers).
- **Compatibility (g16, 4 nodes):** `hier_bf16 + fusion` runs cleanly at 9,738 tok/s/GPU (same as `hier_bf16` alone). `hier_bf16 + overlap_a2a` (`4109233`) and `hier_bf16 + overlap_a2a_nodw` (`4114351`) both fail in Transformer Engine (`CanonicalizeGemmInput`), confirming `--overlap-moe-expert-parallel-comm` is incompatible with the monkey-patched dispatcher even without `--delay-wgrad-compute`.

**Exchange alone** (`bench_hier.py`, one MoE layer, 4,096 tokens per GPU, forward and backward), speed-up over Flat-BF16:

| Model | 2n | 4n | 8n | 2n, `GTOPK=1` | 4n, `GTOPK=1` | 8n, `GTOPK=1` |
|---|---|---|---|---|---|---|
| g4 | 1.11× | 1.04× | 0.91× | 1.37× | 1.68× | 1.90× |
| g8 | 1.71× | 1.50× | 1.19× | 2.20× | 2.77× | 3.28× |
| g16 | 2.57× | 2.29× | 1.60× | 3.32× | 4.45× | **5.00×** |

On 8 nodes for g16, `Hier-BF16` cuts Slingshot traffic 2.22× unrestricted (15.9× with `GTOPK=1`); `Hier-FP8-S1` reaches **1.69×** unrestricted (2.96× byte reduction) and **5.09×** with `GTOPK=1` (**21.1×** Slingshot byte reduction, 224 MB → 7.2 MB dispatch + 14.0 MB combine).

## Headline model (`big`, 40.5B params) *(Darius)*

Hidden 4096, 24 layers, 64 experts, top-8, expert width 2048 (~40.5B total, ~6.4B active). Earlier 4-layer 1-node smoke test: 34,570 tok/s/GPU at 264 TFLOP/s. Full 24-layer runs on 4 and 8 nodes (5 Dec):

![Training speed per GPU for the 40.5B big model on 4 and 8 nodes](img/big.svg)

| Nodes | Config | tok/s/GPU | TFLOP/s/GPU | vs `gg` (or `gg,distopt` on 4n) | Notes |
|---|---|---|---|---|---|
| 4 | `baseline` | crash | – | – | OOM (87.0 / 95 GiB; needs `distopt`) |
| 4 | `grouped_gemm,distopt` | 2,914 | 122.0 | – | fitting baseline on 4n |
| 4 | `grouped_gemm,distopt,recompute` | 2,732 | 114.3 | −6% | |
| 4 | `hier_bf16` + `grouped_gemm,distopt` | 3,878 | 162.3 | +33% | 56.9 GB peak |
| 4 | `hier_bf16` + `gg,fusion,distopt,grouplimit` | 5,688 | 238.1 | +95% | 56.7 GB peak |
| 4 | `hier_bf16` + `gg,distopt,grouplimit` | 5,698 | 238.5 | +96% | 56.7 GB peak |
| 4 | **`hier_fp8` + `gg,distopt,grouplimit`** | **5,772** | **241.6** | **+98% (1.98×)** | **best 4n**; 56.7 GB peak |
| 4 | `gg,fusion,overlap_nodw,distopt,fp8,recompute` | crash | – | – | OOM (NCCL `CUDA calloc async 24 bytes`) |
| 8 | `baseline` | 2,327 | 97.4 | −1% | |
| 8 | `grouped_gemm` | 2,340 | 98.0 | – | |
| 8 | `grouped_gemm,fusion` | 2,384 | 99.8 | +2% | |
| 8 | `grouped_gemm,fp8` | 2,333 | 97.7 | 0% | |
| 8 | `grouped_gemm,grouplimit` | 2,402 | 100.5 | +3% | 52.4 GB peak; flat `grouplimit` alone does almost nothing |
| 8 | `grouped_gemm,distopt` | 2,448 | 102.5 | +5% | |
| 8 | `grouped_gemm,recompute` | 2,290 | 95.9 | −2% | |
| 8 | `grouped_gemm,distopt,overlap_a2a_nodw` | 2,631 | 110.1 | +12% | 67.2 GB peak |
| 8 | `gg,fusion,overlap_nodw,distopt,fp8` | 2,692 | 112.7 | +15% | best stock 8n (+16% vs baseline) |
| 8 | `hier_bf16` + `grouped_gemm` | 2,552 | 106.8 | +9% | 52.5 GB peak |
| 8 | `hier_bf16` + `gg,distopt,grouplimit` | 5,194 | 217.4 | +122% (2.22×) | 45.3 GB peak |
| 8 | `hier_bf16` + `gg,fusion,distopt,grouplimit` | 5,274 | 220.8 | +125% (2.25×) | 45.3 GB peak |
| 8 | `hier_fp8` + `gg,distopt,grouplimit` | 5,454 | 228.3 | +133% (2.33×) | 45.3 GB peak |
| 8 | **`hier_fp8` + `gg,fusion,distopt,grouplimit`** | **5,569** | **233.2** | **+138% (2.38×)** | **best 8n (2.39× vs baseline)**; 45.3 GB peak |
| 8 | `gg,overlap_a2a` (+ `fusion` / + `fp8`, no `distopt`) | crash (3 runs) | – | – | OOM (~258 MiB on 95 GiB GH200) |

- On 4 nodes, `baseline` without `distopt` OOMs; with `distopt`, `hier_bf16` lifts throughput +33% (3,878 tok/s/GPU), and adding `grouplimit` + `hier_fp8` nearly **doubles** throughput to **5,772 tok/s/GPU (241.6 TFLOP/s, 1.98×)** at 56.7 GB peak memory (same loss ~8.28 at step 15). `fusion` adds ~0% on top (5,688 vs 5,698).
- On 8 nodes, `grouplimit` alone on the flat dispatcher gives only +3% (2,402), and the best stock combination (`gg,fusion,overlap_nodw,distopt,fp8`) reaches 2,692 (+16% over baseline). Pairing two-stage deduplication with `grouplimit`, `fusion`, and FP8 dispatch jumps to **5,569 tok/s/GPU (233.2 TFLOP/s, 2.39× over baseline, 2.07× over best stock)** at 45.3 GB peak memory — retaining **96.5% weak-scaling efficiency** going from 4 nodes (16 GPUs) to 8 nodes (32 GPUs).

## 115.8B `gpt-oss-120b` geometry (`gptoss120b`) *(Darius)*

Matches the serving model's architecture in Megatron BF16: 36 layers, hidden 2880, 64 Q / 8 KV heads (`kv_channels=64`), 128 experts, top-4, expert width 2880 (**115.80B total parameters**, ~5.1B active, `vocab_size=32000`), run on **8 Clariden nodes (32× GH200, EP=32)**.

![Training speed per GPU for 115.8B gptoss120b on 8 nodes](img/gptoss120b.svg)

| Config (8 nodes, EP=32; all fitting runs use `distopt,recompute_moe`) | tok/s/GPU | TFLOP/s/GPU | vs flat `gg` | Peak mem | Loss (iter 15) |
|---|---:|---:|---:|---:|---:|
| `distopt,recompute` (no `grouped_gemm`) | crash | – | – | OOM | – |
| `gg,distopt,recompute_moe,overlap_a2a_nodw` | crash | – | – | OOM (87.5 GiB) | – |
| `gg,distopt,recompute_moe` | 3,246 | 101.9 | 1.00× | 67.5 GB | 8.558 |
| `gg,distopt,recompute_moe,grouplimit` | 3,405 | 107.0 | 1.05× | 67.5 GB | 8.557 |
| `gg,fusion,distopt,recompute_moe` | 3,406 | 107.1 | 1.05× | 67.6 GB | 8.556 |
| `hier_bf16` + `gg,distopt,recompute_moe` | 3,234 | 101.6 | 1.00× | 67.4 GB | 8.556 |
| `hier_bf16` + `gg,fusion,distopt,recompute_moe,grouplimit` | 5,000 | 157.1 | 1.54× | 67.4 GB | 8.558 |
| `hier_fp8` + `gg,distopt,recompute_moe,grouplimit` | 5,162 | 162.1 | 1.59× | 67.4 GB | 8.574 |
| **`hier_bf16` + `gg,distopt,recompute_moe,grouplimit`** | **5,169** | **162.4** | **1.59×** | **67.4 GB** | **8.556** |

- **Fitting 115.8B on 32× GH200 (95 GiB):** with standard selective recompute (`core_attn` only), `gptoss120b` completed iteration 1 at 69.3 GB allocated / 82.7 GB reserved and OOM'd by ~90 MiB on iteration 2. Adding `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and `recompute_moe` (`--recompute-modules core_attn moe_act layernorm`, which requires `--moe-grouped-gemm` and does **not** repeat MoE all-to-all) brings peak allocated memory down to **67.4 GB** across all fitting runs.
- **Throughput:** because `k=4` on 8 nodes rarely routes multiple experts per token to the same remote node, unrestricted `hier_bf16` is neutral (1.00×, matching `g4`), and flat `grouplimit` adds only +5%. Combining two-stage deduplication with `grouplimit` jumps to **5,169 tok/s/GPU (162.4 TFLOP/s, 1.59×)** with identical convergence (`8.556` vs `8.558`).

## Serving

Qwen3-30B-A3B, 1 node, TP=4, no optimisations, 512 requests at once (1024 tokens in, 512 out): 1,922 output tokens/s per GPU, median time to first token 3.3 s, median time per following token 50 ms. No serving tricks measured yet.

## Next steps

1. Optional `big` follow-up: `hier_bf16` + `grouplimit` / `distopt` / `hier_fp8` on 4 and 8 nodes to maximise the headline number.
2. Serving: see `docs/serving.md`.
3. Write `report.md` and merge `training-levers` into `main`.

Raw logs are in `results/logs` (215 training runs in `results/train.csv`, 1 serving run in `results/serve.csv`) and `proto/hier_a2a` (38 Megatron runs + 6 standalone exchange benchmarks).
