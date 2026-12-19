# MoE expert granularity vs. network on GH200

## Contents

- [0. Summary](#0-summary)
- [1. Research question and prediction](#1-research-question-and-prediction)
  - [1.1 Expert granularity](#11-expert-granularity)
  - [1.2 Communication cost model](#12-communication-cost-model)
  - [1.3 Network measured](#13-network-measured)
- [2. Setup](#2-setup)
  - [2.1 Cluster and software](#21-cluster-and-software)
  - [2.2 Training metric](#22-training-metric)
  - [2.3 Serving metric](#23-serving-metric)
  - [2.4 Reproducing](#24-reproducing)
- [3. Training](#3-training)
  - [3.1 Unoptimised baseline](#31-unoptimised-baseline)
  - [3.2 Grouped GEMM as the real base](#32-grouped-gemm-as-the-real-base)
  - [3.3 Levers one at a time](#33-levers-one-at-a-time)
  - [3.4 Levers combined on 2, 4 and 8 nodes](#34-levers-combined-on-2-4-and-8-nodes)
  - [3.5 Two-stage token exchange](#35-two-stage-token-exchange)
  - [3.6 Large models](#36-large-models)
  - [3.7 Granularity vs network: measured against predicted](#37-granularity-vs-network-measured-against-predicted)
- [4. Serving](#4-serving)
  - [4.1 Models and baseline](#41-models-and-baseline)
  - [4.2 Levers one at a time](#42-levers-one-at-a-time)
    - [Native FP8 weights](#fp8-weights-on-one-and-two-gpus) · [EAGLE-3](#speculative-decoding-with-eagle-3) · [CUDA graph coverage](#why-qwen3-slowed-down-at-128-requests) · [Low-load repeats](#did-the-low-load-result-hold-on-gpt-oss-120b)
  - [4.3 Best configuration per model](#43-best-configuration-per-model)
  - [4.4 Where the experts live: TP vs EP vs DP attention](#44-where-the-experts-live-tp-vs-ep-vs-dp-attention)
  - [4.5 Load imbalance under EP](#45-load-imbalance-under-ep)
  - [4.6 Granularity sweep on 1, 2 and 4 nodes](#46-granularity-sweep-on-1-2-and-4-nodes)
  - [4.7 Workloads](#47-workloads)
    - [GPUs per copy](#how-many-gpus-should-serve-one-model-copy) · [Prefix caching](#prefix-caching) · [Replica routing](#routing-requests-across-four-copies)
    - [Latency targets](#how-many-requests-per-second-met-our-latency-targets) · [Mixed prompt lengths](#what-happens-to-short-requests-when-long-prompts-arrive)
- [5. Answer to the research question](#5-answer-to-the-research-question)
  - [5.1 Training vs serving](#51-training-vs-serving)
  - [5.2 What the model got right and what it missed](#52-what-the-model-got-right-and-what-it-missed)
- [6. Limitations](#6-limitations)
- [7. Contributions](#7-contributions)
- [Appendix](#appendix)
  - [A. Full result tables and job IDs](#a-full-result-tables-and-job-ids)
  - [B. Detailed write-ups](#b-detailed-write-ups)

## 0. Summary

## 1. Research question and prediction

### 1.1 Expert granularity

### 1.2 Communication cost model

### 1.3 Network measured

## 2. Setup

### 2.1 Cluster and software

### 2.2 Training metric

### 2.3 Serving metric

We measure **throughput** in generated tokens per second per active GPU. After warmup, we count the output tokens in completed requests and divide by the elapsed time and the number of GPUs serving them. The clock runs until the last response finishes. When we split one model copy across several GPUs, we also report the total for that copy.

**Time to first token (TTFT)** includes queueing and prompt processing. **Time per output token (TPOT)** is the average gap between successive tokens in one response. **Inter-token latency (ITL)** measures individual gaps, so it can reveal pauses that a response average hides. We calculate the median and 99th percentile (p99) within each run, then average the corresponding percentiles across runs.

Most tests capped the number of requests in flight and sent a new request as soon as one finished. The [latency](#how-many-requests-per-second-met-our-latency-targets) and [mixed-prompt](#what-happens-to-short-requests-when-long-prompts-arrive) tests scheduled arrivals independently of completions. For those tests we report both the offered rate and the rate of completed requests, including the time to finish the last responses.

### 2.4 Reproducing

## 3. Training

### 3.1 Unoptimised baseline

All training numbers are tokens/s/GPU: hidden size 2048, 16 layers, sequence length 4096, 15 steps on synthetic data, mean of the last 5. Compute per token and total expert parameters are identical across `dense`, `g1`–`g16`; only expert width changes (§1.1).

| Model | 1 node | 2 nodes | 4 nodes | 8 nodes |
|---|---:|---:|---:|---:|
| dense | 41,374 | 39,453 | 27,925 | 34,149 |
| g1 | 22,228 | 27,045 | – | – |
| g2 | 21,080 | 23,024 | 21,351 | – |
| g4 | 15,843 | 16,379 | 15,122 | 11,519 |
| g8 | 10,504 | 12,585 | 8,844 | 6,618 |
| g16 | 6,122 | 7,237 | 4,225 | 3,995 |

g1 and g2 stop early: they have fewer experts than GPUs on 4 or 8 nodes. Finer experts are already slower on a single node, before any cross-node communication, because the stock dispatcher runs each GPU's local experts one after another instead of as one batched job.

### 3.2 Grouped GEMM as the real base

The stock baseline above runs each local expert as its own GEMM; grouped GEMM batches all of a GPU's local experts into one GEMM call instead. Since the baseline's single-node numbers already confound GPU inefficiency with network effects for the finer models, we use grouped GEMM as the base for every lever sweep that follows.

![Training speed per GPU on 1 to 8 nodes, without optimisations and with grouped GEMM](docs/img/grouped_gemm.svg)

| Model | 1 node | 2 nodes | 4 nodes | 8 nodes | 1-node gain over baseline |
|---|---:|---:|---:|---:|---:|
| g1 | 25,959 | 25,489 | – | – | 1.2× |
| g2 | 24,877 | 22,640 | 21,556 | – | 1.2× |
| g4 | 23,437 | 19,021 | 14,228 | 11,520 | 1.5× |
| g8 | 21,605 | 12,669 | 8,888 | 6,744 | 2.1× |
| g16 | 17,610 | 7,619 | 4,665 | 4,136 | 2.9× |

- On one node, grouped GEMM is a large win for fine experts, and the win grows with granularity (1.2× at g1 up to 2.9× at g16). A gap remains even so: g16 is still 32% slower than g1 on one node, since more, smaller GEMMs are still less efficient per FLOP.
- Across nodes it gives almost nothing: within about 12% of the baseline for every model. The GPUs are waiting on the network, so computing their local experts faster does not help.
- With GEMM efficiency now controlled for, the network cliff predicted in §1.2 is directly visible in the node-to-node drop: from 1 to 8 nodes, g4 loses 51%, g8 69%, g16 77%.

### 3.3 Levers one at a time

Change in speed when one lever is added to grouped GEMM, same model and node count (latest finished run per config). The first column is grouped GEMM alone, in tokens/s/GPU.

![Change in speed for each lever added to grouped GEMM, per model and node count](docs/img/levers.svg)

**1 node**

| Model | grouped GEMM | fusion | overlap_a2a | fp8 | distopt | recompute | grouplimit |
|---|---:|---:|---:|---:|---:|---:|---:|
| g1 | 25,959 | +5% | −20% | −5% | −4% | −6% | – |
| g2 | 24,877 | +7% | −7% | −10% | −4% | −6% | – |
| g4 | 23,437 | +2% | −5% | −15% | 0% | −9% | – |
| g8 | 21,605 | +3% | −11% | −26% | −4% | −3% | – |
| g16 | 17,610 | +5% | −8% | −31% | −4% | −6% | – |

**2 nodes**

| Model | grouped GEMM | fusion | overlap_a2a | fp8 | distopt | recompute | grouplimit |
|---|---:|---:|---:|---:|---:|---:|---:|
| g1 | 25,489 | +6% | crash | −8% | +4% | −5% | −4% |
| g2 | 22,640 | +7% | +3% | −11% | −1% | −4% | −3% |
| g4 | 19,021 | −5% | +11% | −3% | −1% | 0% | −1% |
| g8 | 12,669 | +4% | +27% | 0% | +2% | 0% | 0% |
| g16 | 7,619 | +2% | +13% | −3% | 0% | −1% | 0% |

**4 nodes**

| Model | grouped GEMM | fusion | overlap_a2a | fp8 | distopt | recompute | grouplimit |
|---|---:|---:|---:|---:|---:|---:|---:|
| g2 | 21,556 | +3% | crash | −9% | −2% | −5% | −5% |
| g4 | 14,228 | +7% | +18% | −6% | −15% | +2% | +2% |
| g8 | 8,888 | −2% | +19% | −1% | 0% | +1% | −6% |
| g16 | 4,665 | +10% | +8% | +6% | 0% | +10% | +6% |

**8 nodes**

| Model | grouped GEMM | fusion | overlap_a2a | fp8 | distopt | recompute | grouplimit |
|---|---:|---:|---:|---:|---:|---:|---:|
| g4 | 11,520 | −2% | crash | −3% | −5% | −6% | −4% |
| g8 | 6,744 | +6% | +13% | +2% | +5% | +5% | +7% |
| g16 | 4,136 | −4% | +2% | −2% | −3% | −4% | −6% |

Noise, checked with 11 repeats: repeated `grouped_gemm` runs differ by 0.3–1.2% on g16, 0.9–6.6% on g8, and 4.5–8.9% on g4 (one g4 2-node repeat was 17,460 vs 19,021, which explains the apparent +6–9% other levers appear to get there). Repeated `overlap_a2a` runs spread by 1.3–2.9%, except 4-node g8 (9,546 vs 10,592, 11%) and 4-node g16 (5,766 vs 5,033, 15%).

- **Comm overlap (`overlap_a2a`) is the only stock lever that clearly helps across nodes.** It was faster in all 9 multi-node runs that finished.
- **It crashes whenever a GPU holds exactly one expert** (g1 on 2 nodes, g2 on 4, g4 on 8), with a Transformer Engine grouped-GEMM assertion, with or without delayed weight gradients.
- **Fusion is a small, consistent gain on 1–2 nodes** (+2% to +7%, aside from a noisy g4 2-node point), mixed on 4 and 8.
- **FP8 makes the MoE models slower on one node** (−5% to −31%, worst at the finest granularity), with no clear pattern across nodes.
- **Distributed optimizer, recompute and group-limited routing give no consistent gain** against the flat exchange; recompute costs 3–9% on one node.

### 3.4 Levers combined on 2, 4 and 8 nodes

![Speed on 2 nodes with grouped GEMM, comm overlap and fusion, against the 1-node speed](docs/img/combined.svg)

| Nodes | Model | grouped GEMM | + overlap | + fusion + overlap | vs grouped GEMM | share of 1-node |
|---|---|---:|---:|---:|---:|---:|
| 2 | g2 | 22,640 | 23,306 | 19,464 | −14% | 78% |
| 2 | g4 | 19,021 | 21,019 | 21,460 | +13% | 92% |
| 2 | g8 | 12,669 | 16,119 | 15,189 | +20% | 70% |
| 2 | g16 | 7,619 | 8,634 | 8,946 | +17% | 51% |
| 4 | g4 | 14,228 | 16,721 | 17,398 | +22% | 74% |
| 4 | g8 | 8,888 | 10,592 | 10,765 | +21% | 50% |
| 4 | g16 | 4,665 | 5,033 | 5,657 | +21% | 32% |
| 8 | g8 | 6,744 | 7,623 | 7,322 | +9% | 34% |
| 8 | g16 | 4,136 | 4,239 | 4,273 | +3% | 24% |

Fusion on top of overlap adds a few percent on 4 nodes, is mixed on 2 and 8 nodes, and hurts g2 on 2 nodes. On 8 nodes, stock levers barely move g16 (4,273 vs 4,136 tok/s/GPU, still only 24% of its 1-node speed) — the flat all-to-all remains the bottleneck no matter which stock lever is layered on top.

Overlap without delayed weight gradients (`overlap_a2a_nodw`, needed since the container's Transformer Engine predates the version `--delay-wgrad-compute` requires) was tried twice: g8 on 2 nodes reached 15,496 (+22% over grouped GEMM alone), g4 on 4 nodes reached 13,976 (−2%).

### 3.5 Two-stage token exchange

The stock exchange sends a separate copy of a token over the network for every expert it is routed to. With g16, a token goes to 16 experts, and on 4 or 8 nodes several of those usually sit on the same remote node — so the same token crosses the slow Slingshot link more than once. The two-stage exchange (`proto/hier_a2a`) sends each token at most once to each remote node over Slingshot; that node then copies it to its own GPUs over NVLink, about 6× faster. Results travel back the same way, summed inside the node before crossing the network again. It replaces Megatron's token dispatcher at run time without modifying the Megatron checkout.

We verified correctness before trusting the throughput numbers: outputs and gradients match the stock exchange to rounding error (relative 1e-7 in FP32) on 2, 4 and 8 nodes, both unrestricted and with group-limited routing (`GTOPK=1`).

**Inside Megatron**, on top of grouped GEMM, same settings as the sweep above (losses at step 15 match the flat runs, 8.71–8.75):

![Flat grouped GEMM vs best stock levers vs two-stage hierarchical exchange on 2, 4 and 8 nodes](docs/img/hier_a2a.svg)

| Nodes | Model | Flat `gg` | `hier_bf16` | `hier_fp8` | `hier_bf16` + `grouplimit` | Best vs flat `gg` | Share of 1-node |
|---|---|---:|---:|---:|---:|---:|---:|
| 2 | g4 | 19,021 | 16,890 (0.89×) | – | 17,827 (0.94×) | 0.94× | 76% |
| 2 | g8 | 12,669 | 14,158 (1.12×) | – | 16,198 (1.28×) | 1.28× | 75% |
| 2 | g16 | 7,619 | 13,321 (1.75×) | – | 14,811 (1.94×) | **1.94×** | 84% |
| 4 | g4 | 14,228 | 13,271 (0.93×) | – | 16,950 (1.19×) | 1.19× | 72% |
| 4 | g8 | 8,888 | 11,211 (1.26×) | – | 15,925 (1.79×) | 1.79× | 74% |
| 4 | g16 | 4,665 | 9,724 (2.08×) | 9,950 (2.13×) | 12,914 (2.77×) | **2.77×** | 73% |
| 8 | g4 | 11,520 | 10,426 (0.91×) | – | 15,120 (1.31×) | 1.31× | 65% |
| 8 | g8 | 6,744 | 7,701 (1.14×) | – | 14,676 (2.18×) | 2.18× | 68% |
| 8 | g16 | 4,136 | 6,337 (1.53×) | 6,926 (1.67×) | **12,623 (3.05×)** | **3.05×** | **72%** |

- **Without group-limited routing**, `hier_bf16` beats flat `gg` whenever `k` is large enough that duplicate node copies exist (g8: 1.12–1.26×, g16: 1.53–2.08×), but trails by 7–11% on g4, where few tokens hit multiple experts on the same remote node, so the extra local copy step is pure overhead. Adding FP8 on the cross-node dispatch stage (`hier_fp8`) lifts g16 to 2.13× on 4 nodes and 1.67× on 8 nodes.
- **With group-limited routing** (`grouplimit`, `GTOPK=1`), the two levers compound: `grouplimit` gave almost nothing on the flat dispatcher (§3.3), but pairing it with two-stage deduplication removes nearly all Slingshot traffic, lifting every model on 4 and 8 nodes. g16 on 8 nodes goes from 4,136 to **12,623 tok/s/GPU (3.05×)**, recovering **72% of 1-node speed**, against 24% for the best stock combination (§3.4).
- **Compatibility (g16, 4 nodes):** `hier_bf16 + fusion` runs cleanly at 9,738 tok/s/GPU (same as `hier_bf16` alone). `hier_bf16 + overlap_a2a` and `hier_bf16 + overlap_a2a_nodw` both fail in Transformer Engine with the same assertion as in §3.3, confirming `--overlap-moe-expert-parallel-comm` is incompatible with the monkey-patched dispatcher regardless of delayed weight gradients.

**Isolating the exchange itself** (`bench_hier.py`, one MoE layer, 4,096 tokens per GPU, forward and backward), speed-up over the flat BF16 exchange:

| Model | 2n | 4n | 8n | 2n, `GTOPK=1` | 4n, `GTOPK=1` | 8n, `GTOPK=1` |
|---|---:|---:|---:|---:|---:|---:|
| g4 | 1.11× | 1.04× | 0.91× | 1.37× | 1.68× | 1.90× |
| g8 | 1.71× | 1.50× | 1.19× | 2.20× | 2.77× | 3.28× |
| g16 | 2.57× | 2.29× | 1.60× | 3.32× | 4.45× | **5.00×** |

This isolates the effect the mechanism is built on: on 8 nodes for g16, `hier_bf16` cuts Slingshot traffic 2.22× unrestricted (15.9× with `GTOPK=1`); `hier_fp8` reaches 1.69× unrestricted (2.96× byte reduction) and 5.09× with `GTOPK=1` (21.1× Slingshot byte reduction: 224 MB falls to 7.2 MB dispatch + 14.0 MB combine). The two-stage exchange works by raising the effective per-GPU bandwidth term in the d* model (§1.2) rather than changing GPU compute, which is why it pays off most exactly where the flat exchange sends the most duplicate copies — fine granularity, many nodes, unrestricted routing.

### 3.6 Large models

The granularity sweep above fixes active compute per token to isolate expert width. These two models instead target realistic headline sizes, combining the best levers from §3.2–3.5.

**`big`, 40.5B total / 6.4B active** (hidden 4096, 24 layers, 64 experts, top-8, expert width 2048):

![Training speed per GPU for the 40.5B big model on 4 and 8 nodes](docs/img/big.svg)

| Nodes | Config | tok/s/GPU | TFLOP/s/GPU | vs best fitting stock | Notes |
|---|---|---:|---:|---:|---|
| 4 | `baseline` | crash | – | – | OOM (87.0 / 95 GiB; needs `distopt`) |
| 4 | `grouped_gemm,distopt` | 2,914 | 122.0 | – | fitting baseline on 4n |
| 4 | `hier_bf16` + `gg,distopt` | 3,878 | 162.3 | +33% | 56.9 GB peak |
| 4 | **`hier_fp8` + `gg,distopt,grouplimit`** | **5,772** | **241.6** | **+98% (1.98×)** | **best 4n**; 56.7 GB peak |
| 8 | `baseline` | 2,327 | 97.4 | −1% | |
| 8 | `grouped_gemm` | 2,340 | 98.0 | – | |
| 8 | best stock (`gg,fusion,overlap_a2a_nodw,distopt,fp8`) | 2,692 | 112.7 | +15% | +16% vs baseline |
| 8 | `hier_bf16` + `grouped_gemm` | 2,552 | 106.8 | +9% | 52.5 GB peak |
| 8 | **`hier_fp8` + `gg,fusion,distopt,grouplimit`** | **5,569** | **233.2** | **+138% (2.39× vs baseline)** | **best 8n**; 45.3 GB peak |

On 4 nodes, `baseline` without `distopt` OOMs; with it, `hier_bf16` alone lifts throughput +33%, and stacking `grouplimit` with `hier_fp8` nearly doubles it to **5,772 tok/s/GPU (241.6 TFLOP/s, 1.98×)** at 56.7 GB peak, same loss (~8.28 at step 15) as the flat run. On 8 nodes, `grouplimit` alone on the flat dispatcher gives only +3%, and the best all-stock combination reaches only +16% over baseline; pairing two-stage deduplication with `grouplimit`, `fusion` and FP8 dispatch instead reaches **5,569 tok/s/GPU (233.2 TFLOP/s, 2.39× over baseline)** at 45.3 GB peak — **96.5% weak-scaling efficiency** going from 4 nodes (16 GPUs) to 8 nodes (32 GPUs).

**`gptoss120b`, 115.8B total / 5.1B active** — matches the serving model's released architecture in Megatron BF16 (36 layers, hidden 2880, 64 Q / 8 KV heads, 128 experts, top-4, expert width 2880), run on 8 nodes (32× GH200, EP=32):

![Training speed per GPU for 115.8B gptoss120b on 8 nodes](docs/img/gptoss120b.svg)

| Config (8 nodes, EP=32; all fitting runs use `distopt,recompute_moe`) | tok/s/GPU | TFLOP/s/GPU | vs flat `gg` | Peak mem |
|---|---:|---:|---:|---:|
| `gg,distopt,recompute_moe` | 3,246 | 101.9 | 1.00× | 67.5 GB |
| `gg,distopt,recompute_moe,grouplimit` | 3,405 | 107.0 | 1.05× | 67.5 GB |
| `hier_bf16` + `gg,distopt,recompute_moe` | 3,234 | 101.6 | 1.00× | 67.4 GB |
| **`hier_bf16` + `gg,distopt,recompute_moe,grouplimit`** | **5,169** | **162.4** | **1.59×** | **67.4 GB** |

- **Fitting 115.8B on 32× GH200 (95 GiB each):** with ordinary selective recompute (`core_attn` only) the model OOM'd on iteration 2. `recompute_moe` (`--recompute-modules core_attn moe_act layernorm`, which requires grouped GEMM and does not repeat the MoE all-to-all) plus `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` brought peak allocated memory down to 67.4 GB.
- **Throughput:** at `top-4`, few tokens route to more than one expert on the same remote node, so unrestricted `hier_bf16` is neutral here (1.00×, matching the g4 result in §3.5) and flat `grouplimit` alone adds only +5%. Combining two-stage deduplication with `grouplimit` reaches **5,169 tok/s/GPU (162.4 TFLOP/s, 1.59×)** with matching convergence.

Both headline models confirm §3.5's pattern at realistic scale: the two-stage exchange is only worth it combined with group-limited routing, and the gain grows with how many experts each token is routed to.

### 3.7 Granularity vs network: measured against predicted

The communication cliff predicted in §1.2 is `d* = C / (2·B)`: the network stays hidden only while expert width `d` is at least `d*`. Using 300 TFLOP/s achieved compute and the measured per-GPU all-to-all bandwidth (§1.3):

| Nodes | Bandwidth | d* | g1 · 8192 | g2 · 4096 | g4 · 2048 | g8 · 1024 | g16 · 512 |
|---|---:|---:|---|---|---|---|---|
| 1 | 262 GB/s | 571 | hidden | hidden | hidden | hidden | waits |
| 2 | 40.2 GB/s | 3,731 | hidden | hidden | waits | waits | waits |
| 4 | 24.3 GB/s | 6,173 | hidden | waits | waits | waits | waits |
| 8 | 18.2 GB/s | 8,242 | waits | waits | waits | waits | waits |

Two things hold up against the measured results in §3.1–3.4:

- **The predicted order matches.** The 2-node grouped-GEMM measurements (§3.2) agree with the "hidden"/"waits" split: going from 1 to 2 nodes costs g1 2% and g2 9% (both predicted hidden), but g4 19%, g8 41% and g16 57% (all predicted to wait). The cliff sits between g2 and g4 on 2 nodes, exactly where the table puts it.
- **The predicted magnitude is pessimistic**, because the model assumes 300 TFLOP/s achieved compute while the MoE runs in §3.1–3.2 reach only 135–200 TFLOP/s in practice. That is why, for example, g2 on 4 nodes loses only 13% in the baseline sweep although the table marks it as waiting on the network — the GPUs are not actually fast enough to need all of `B` in the first place.

The two-stage exchange in §3.5 is consistent with the same model rather than a separate effect: it does not raise achieved compute `C`, it raises the effective bandwidth `B` each token sees, by merging the Slingshot hop for however many of a token's experts share a remote node. That is also why its payoff tracks top-k and node count exactly as the d* model would predict for a higher effective `B` — negligible at `g4`/`top-4` (§3.6, `gptoss120b`), largest at `g16` on 8 nodes where the most duplicate hops exist to remove (§3.5).

## 4. Serving

We ran the single-node serving experiments on Clariden with four GH200 GPUs per node. We use Qwen3 for Qwen3-30B-A3B and Mixtral for Mixtral-8x7B. The native FP8, EAGLE-3 and [workload experiments](#47-workloads) used vLLM `0.27.1+93523f72.dev` and passages from *War and Peace*. Unless specified, these results average two runs per setting with 1,024 input tokens and 512 output tokens per request.

### 4.1 Models and baseline

### 4.2 Levers one at a time

#### FP8 weights on one and two GPUs

We compared the released FP8 and BF16 versions of Qwen3 with prefix caching disabled and the key-value (KV) cache at its default precision. On one GPU (TP1), each expert was 768 elements wide. With tensor parallelism across two GPUs (TP2), each slice was 384 elements wide. Both widths fit whole 128-element FP8 blocks, so we could use stock vLLM.

For each GPU count, we ran both versions on the same node at 256 concurrent requests and reversed the order for the second pair. Each run used a fresh server, 256 warmup requests and 512 measured requests. We averaged the two paired throughput gains.

| GPUs per copy | BF16 tokens/s/GPU | FP8 tokens/s/GPU | Throughput gain | p99 first token, BF16 | p99 first token, FP8 |
|---:|---:|---:|---:|---:|---:|
| 1 | 5,517 | 8,130 | **47.4%** | 10.57 s | 4.97 s |
| 2 | 5,243 | 5,672 | **8.2%** | 4.13 s | 4.04 s |

With one GPU, BF16 used almost the entire KV cache. FP8 weights left room for a larger cache, and the highest usage we recorded was 72%. On two GPUs even BF16 used at most 28%. The larger gain on one GPU is consistent with reduced cache pressure, though changing precision also affects computation. We measured 8,130 tokens/s on a single busy GPU. We did not test four simultaneous FP8 copies at that load.

#### Speculative decoding with EAGLE-3

EAGLE-3 proposes tokens for the model to verify in one step. On Qwen3 and gpt-oss-120B, we compared five draft tokens per step with ordinary decoding at 8, 32, 128, 256 and 512 concurrent requests. Both methods used four GPUs (TP4), greedy decoding, CUDA graphs and the same prompts. We used the released RedHatAI EAGLE-3 heads and disabled prefix caching.

On Qwen3, EAGLE-3 raised throughput by **27% at 8 concurrent requests** and 8% at 32. At 128, throughput fell by **56%** relative to ordinary decoding. The model accepted about 32% of draft tokens at both 32 and 128 requests, so acceptance alone was unlikely to explain the drop.

Ordinary decoding led on both models at 128, 256 and 512 requests. At 512 we replaced incomplete runs with [verified retries](results/spec-final.csv). The gpt-oss speculative retries also used a lower GPU memory utilisation limit (0.82), so that comparison changed two settings.

##### Why Qwen3 slowed down at 128 requests

In a separate sweep at 32, 64, 80, 96 and 128 concurrent requests, we traced which decoding steps used a CUDA graph. With five drafts, each active request needed six token positions. The largest default graph covered 498 positions, enough for 83 requests decoding together. With the default settings, all 1,037 observed steps with 84 or more requests decoding together ran without a graph. We excluded steps that also processed prompts. The number decoding together could be smaller than the number in flight.

At 128 concurrent requests, extending the largest graph to 1,008 positions raised coverage from 43% to 100% and throughput from 1,511 to 2,774 tokens/s/GPU. That narrowed the gap to ordinary decoding from 50% to 8% in this sweep. With two drafts and the default graphs, throughput reached 2,958 tokens/s/GPU, close to ordinary decoding at 3,020.

![At 96 and 128 concurrent requests, larger CUDA graphs restored full coverage and recovered most of the throughput lost with five proposed tokens.](docs/img/workload_graph.svg)

##### Did the low-load result hold on gpt-oss-120B?

At 8 and 32 concurrent requests, EAGLE-3 lost throughput in the first pair and gained it in the second. We ran four more pairs at both loads and varied which method ran first. At 8 requests, EAGLE-3 reduced median TPOT in all six pairs. The mean of those medians fell from 4.67 to 3.66 ms (22%), while mean throughput barely changed, from 390 to 389 tokens/s/GPU. At 32 requests, EAGLE-3 lost 12% of throughput on average and beat ordinary decoding in only one pair.

### 4.3 Best configuration per model

### 4.4 Where the experts live: TP vs EP vs DP attention

### 4.5 Load imbalance under EP

### 4.6 Granularity sweep on 1, 2 and 4 nodes

### 4.7 Workloads

#### How many GPUs should serve one model copy?

We varied the number of GPUs serving one BF16 copy while keeping the load at **256 concurrent requests per copy**. We used distinct prompts and disabled prefix caching. For TP4 we reused the matching cache-off runs from the [prefix experiment](#prefix-caching). As we added GPUs, total throughput rose while throughput per GPU fell.

| Model | GPUs per copy | Output tokens/s per copy | Output tokens/s per GPU | p99 first token |
|---|---:|---:|---:|---:|
| Qwen3-30B-A3B | 1 | 5,511 | 5,511 | 10.78 s |
| Qwen3-30B-A3B | 2 | 10,432 | 5,216 | 4.15 s |
| Qwen3-30B-A3B | 4 | 15,611 | 3,903 | 2.77 s |
| Mixtral-8x7B | 2 | 5,250 | 2,625 | 11.17 s |
| Mixtral-8x7B | 4 | 9,330 | 2,332 | 5.65 s |

On Qwen3, TP2 retained 95% of TP1’s per-GPU throughput and more than halved p99 TTFT. On one GPU, Mixtral loaded its weights but [could not allocate the KV cache](results/tp-scaling.md) under our settings. Changing the GPU count changed both the work per GPU and the communication between GPUs, so we cannot attribute the drop in efficiency to communication alone.

#### Prefix caching

We tested Qwen3 and Mixtral on four GPUs with prefix caching on and off at 256 concurrent requests. In one workload, all prompts shared the first 768 of their 1,024 tokens. In the other, each prompt started with a different passage. The last 256 tokens matched across each pair of prompts. We sent 256 warmup requests from the same workload before measuring 512 more. This primed the cache in the shared-prefix test.

With a shared prefix, caching raised throughput by **29% on Qwen3 and 39% on Mixtral**. With distinct prefixes, throughput changed by only +0.4% and +2.0%. In the shared case, p99 TTFT fell on both models even as median TTFT rose. On Mixtral, the p99 fell from 5.65 to 2.06 seconds while the median rose from 0.75 to 1.29 seconds.

#### Routing requests across four copies

Could four independent single-GPU copies of Qwen3 beat one four-GPU copy? We kept **256 concurrent requests across the node**, enabled prefix caching and gave each GPU 24 GiB of KV cache. Each request drew its first 768 tokens from a pool of 512 prefixes. We used server timings for TTFT in this non-streaming test. The latency and streaming tests below timed responses at the client.

We compared round-robin routing, choosing the least busy copy and assigning each prefix to a fixed copy. A fourth policy kept the fixed assignment unless that copy had at least eight more requests in flight than the least busy copy. In that case the least busy copy took the request.

With uniformly sampled prefixes, fixed assignment gave the shortest p99 TTFT (460 ms). When one prefix accounted for 35% of requests, the busiest copy had 2.6 times the mean number of requests in flight across replicas. Allowing requests to move to another copy cut p99 TTFT from **931 to 615 ms**.

Choosing the least busy copy gave the highest throughput among the four-copy options. One four-GPU copy still beat it by 33% under uniform demand and 32% with a popular prefix. Multiplying the isolated TP1 result by four would assume 1,024 requests in flight across the node.

![Throughput, prefix reuse and first-token latency for one four-GPU copy and four ways of routing requests across single-GPU copies.](docs/img/workload_routing.svg)

#### How many requests per second met our latency targets?

We sent 2,048 requests to one four-GPU copy at each of six offered rates (4, 8, 16, 24, 32 and 40 requests/s). We disabled prefix caching and used distinct prompts. We scheduled arrivals independently of earlier completions and reversed the rate order on the second run.

A rate passed if **both runs** met the p99 limits of one second for TTFT and 50 ms for TPOT, completed every request and sustained at least 90% of the offered rate.

| Model | Highest tested rate that passed | Completed requests/s | Output tokens/s/GPU | p99 first token | p99 time per output token |
|---|---:|---:|---:|---:|---:|
| Qwen3-30B-A3B | 24 requests/s | 22.51 | 2,881 | 299 ms | 32.7 ms |
| Mixtral-8x7B | 16 requests/s | 15.24 | 1,950 | 185 ms | 25.2 ms |

At 32 requests/s, Qwen3 gained 8% throughput over 24 requests/s, but p99 TTFT rose from 0.30 to 1.70 seconds and p99 TPOT reached 65 ms. Mixtral still met the TTFT target at 24 requests/s, but its p99 TPOT reached 69 ms. Both models also dropped below 90% of the offered rate at those points.

Even at the highest passing rates, the p99 **individual token gap** was 65 ms for Qwen3 and 67 ms for Mixtral. The 50 ms limit applies to the average gap within each response. The next test measures those pauses directly.

#### What happens to short requests when long prompts arrive?

On Qwen3 with four GPUs, we replayed 800 arrivals at an average of 12 requests/s. Within each run, we kept the arrival schedule fixed and lengthened 0%, 5%, 10% or 25% of the prompts from 256 to 16,384 tokens. Every response contained 128 tokens. We recorded token arrivals at the client, assigning the same timestamp to tokens delivered together.

We varied how many tokens vLLM could schedule per step. With 25% long prompts, reducing the budget from 32,768 to 8,192 cut the p99 gap between tokens for short requests from **204 to 109 ms**. Both settings completed about 11.8 requests/s. At 2,048 tokens per step the gap fell to 64 ms, but the server completed only 8.36 requests/s and p99 TTFT for short requests rose from about one second to 27 seconds. At this arrival rate, 8,192 shortened pauses with little change in throughput.

![Short requests on Qwen3 as the share of long prompts increases. The panels show individual token gaps, the longest pause per response and the wait for the first token.](docs/img/workload_mixed.svg)

*Each line represents a token budget. The bars span the two runs. The middle panel takes the longest pause in each response before calculating the 99th percentile.*

## 5. Answer to the research question

### 5.1 Training vs serving

Training throughput measures tokens processed per second per GPU. In serving, the configuration that makes the most efficient use of each GPU can also leave users waiting longer. At 256 concurrent requests per Qwen3 copy, moving from one GPU to four [cut p99 TTFT](#how-many-gpus-should-serve-one-model-copy) from 10.78 to 2.77 seconds, while throughput per GPU fell by 29%.

### 5.2 What the model got right and what it missed

The [granularity sweep](#46-granularity-sweep-on-1-2-and-4-nodes) measures the cost of communication at a fixed load per GPU. Choosing how to serve a fixed number of users also requires accounting for batch size and cache reuse. In the [replica test](#routing-requests-across-four-copies), four independent copies avoided inter-GPU communication but split 256 requests across four queues and caches. Under uniform demand, one TP4 copy delivered 33% more tokens per second than the fastest replica policy.

## 6. Limitations

The single-node workload tests used passages from one book and fixed output lengths. The [latency sweep](#how-many-requests-per-second-met-our-latency-targets) identifies the highest passing rate among six tested rates. The exact cutoff between adjacent rates remains unknown. The FP8 tests measured speed and latency only, leaving answer quality untested.

## 7. Contributions

**Christophe Hatoum** set up the cluster environment (containers, Megatron-LM checkout, `env/setup.sh`), built the all-to-all bandwidth benchmark and the training/serving job harness (`bench/submit.sh`, `bench/parse.py`, `bench/sweep.sh`), defined the granularity model family (`dense`, `g1`–`g16`) and training levers (`bench/train/`), wrote the `d* = C/(2B)` communication-cost prediction (`theory/roofline.py`) and the project explainer, and ran the unoptimised and grouped-GEMM training baselines (§3.1–3.2).

**Darius Foodeei** ran the training lever sweeps one at a time and combined (§3.3–3.4), designed and verified the two-stage hierarchical (NVLink-then-Slingshot) token dispatcher (§3.5, `proto/hier_a2a`), and trained the two headline models, `big` (40.5B) and `gptoss120b` (115.8B), to find the best combination of levers at realistic scale (§3.6). He also ran a separate real-data iso-wallclock granularity campaign on FineWeb-Edu comparing hard node-limited and soft topology-aware routing (`exp/iso_wallclock`, Appendix B), and built the training results page and its charts (`docs/results.md`, `bench/plot.py`).

**Alexandros Pantalos** built the serving workload benchmarks and compared GPU counts per copy, native Qwen3 FP8 and BF16 weights at TP1 and TP2, prefix caching and request routing across independent replicas. He measured throughput under latency targets and the effect of long prompts on short responses. He also evaluated EAGLE-3 on Qwen3 and gpt-oss-120B and instrumented vLLM to show how gaps in CUDA graph coverage accounted for most of Qwen3’s slowdown at 128 concurrent requests.

## Appendix

### A. Full result tables and job IDs

- (Christophe, Darius) [Training results](results/train.csv) (215 runs across baseline, grouped GEMM, one-at-a-time and combined levers, headline models), raw logs in `results/logs/`; [network bandwidth prediction](theory/roofline.py) against measured all-to-all bandwidth (§1.3, §3.7).
- (Darius) [Two-stage exchange results](docs/results.md#two-stage-token-exchange-darius) (38 Megatron runs + 6 standalone exchange benchmarks, `proto/hier_a2a`); [iso-wallclock campaign results](exp/iso_wallclock/results_summary.csv) and [per-step curves](exp/iso_wallclock/results_curves.csv).
- (Alexandros) [GPUs per copy](results/tp-4106640-a0.csv), [prefix caching](docs/serving.md#prefix-caching-alexandros), [latency targets](docs/serving.md#throughput-at-a-latency-target-alexandros), [speculative decoding and retries](results/spec-final.csv), [six low-load repeats](docs/serving.md#six-paired-repeats-on-gpt-oss-at-low-load), [CUDA graph coverage](docs/serving.md#why-five-drafts-slow-down-on-qwen3), [replica routing](docs/serving.md#routing-results), [mixed prompt lengths](docs/serving.md#streaming-results) and [FP8 weights](docs/serving.md#fp8-weights-at-tp1-and-tp2).

### B. Detailed write-ups

- (Christophe, Darius) [Training results page and charts](docs/results.md); [plain-language explainer of granularity, nodes and the communication cliff](docs/explainer.md); [two-stage dispatcher prototype](proto/hier_a2a); [iso-wallclock granularity campaign on real data](exp/iso_wallclock/RESULTS.md)
- (Theo and Alexandros) [Serving experiments on GH200](docs/serving.md)
- (Alexandros) [Workload benchmark instructions](bench/README.md#prefix-caching-on-real-text-prompts) and [plotting script](bench/plot_serving_workloads.py)
