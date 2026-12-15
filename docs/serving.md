# Serving MoE models on GH200 with vLLM

LSAIE Track A · serving results · 13 Dec 2026 · deadline 20 Dec

Serving work by Theo and Alexandros unless marked otherwise. Every chart is drawn from `results/serve.csv` by `python3 bench/plot_serve.py`; points still running are drawn as dashed **TBD** boxes and fill in when the script is rerun. Training results are in `docs/results.md`.

**Question:** how fast can one Clariden node (4 GH200 GPUs) serve a released MoE model, which optimisations help, and how does that depend on expert granularity? We compare a fine-grained model (Qwen3-30B-A3B, 128 small experts) with a coarse one (Mixtral-8x7B, 8 large experts), and add two larger fine-grained models (gpt-oss-120b, Qwen3-235B-A22B).

**Workload experiments (Alexandros).** We also tested how [shared prompt prefixes](#prefix-caching-alexandros) and the [number of GPUs per model copy](#gpus-per-model-copy-alexandros) affect throughput. We measured [how much traffic Qwen3 and Mixtral could serve within latency targets](#throughput-at-a-latency-target-alexandros) and [when speculative decoding helped](#speculative-decoding-alexandros). On Qwen3, we [traced the slowdown with five EAGLE-3 drafts](#why-five-drafts-slow-down-on-qwen3) to decode batches that exceeded the largest captured CUDA graph.

**15 Dec 2026 · Qwen3 follow-ups (Alexandros).** We tested [how to route requests across four replicas](#routing-results), [how long prompts interrupt streaming](#streaming-results) and [where native FP8 weights help](#fp8-weights-at-tp1-and-tp2). The [workload results](#workload-results-alexandros) use per-job CSVs and a [separate plotting script](../bench/plot_serving_workloads.py). The original four-GPU charts use the [main-branch data](https://github.com/lsaie-fall-2026/a16/blob/72b4bb60fe03468dd51122432e49db67f140a6bc/results/serve.csv) and [plotter](https://github.com/lsaie-fall-2026/a16/blob/72b4bb60fe03468dd51122432e49db67f140a6bc/bench/plot_serve.py).

**Contents:** [Summary](#summary) · [How we optimised](#how-we-optimised) · [Setup](#setup) · [1. CUDA graphs](#1-cuda-graphs) · [2. Load](#2-load-how-many-requests-at-once) · [3. Precision](#3-precision-kv-cache-and-weights) · [4. Long prompts](#4-long-prompts) · [5. Where the experts live](#5-where-the-experts-live-tp-ep-and-one-engine-per-gpu) · [6. EP over two nodes](#6-ep-over-two-nodes) · [7. Kernels](#7-kernels) · [8. Chunked prefill](#8-chunked-prefill) · [9. Larger models](#9-larger-models) · [10. Granularity sweep](#10-granularity-sweep-with-the-training-models) · [Unoptimised and best numbers](#unoptimised-and-best-numbers) · [Pending results](#pending-results) · [Measurement notes](#measurement-notes) · [Progress log](#progress-log)

## Summary

![Best serving throughput per model against the unoptimised server](img/serve_headline.svg)

| Model | Best tokens/s per GPU | Setting | Requests at once | Unoptimised, same job and load | Gain | vLLM defaults, same job | Gain over defaults | Median time per token |
|---|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | **5,133** | DP attention (one engine per GPU, experts sliced) + FP8 KV cache | 512 | 2,371 | 2.2× | 4,193 | +22% | 21.8 ms |
| Mixtral-8x7B | **3,105** | CUDA graphs to batch 1,024 + FP8 KV cache + H200 MoE kernel settings | 1,024 | 2,858 | 1.09× | 2,859 | +9% | 64.7 ms |
| gpt-oss-120b | **3,752** | vLLM defaults (no lever beat them) | 1,024 | not measured (1,784 at 512) | 2.0× at 512 | 3,752 | – | 56 ms |
| Qwen3-235B-A22B (FP8) | **1,474** | DP attention + FP8 KV cache | 512 | 642 | 2.3× | 1,122 | +31% | 77.0 ms |

Jobs 4156079, 4156080, 4108483 (gpt-oss-120b at 1,024; 4113254 at 512), 4171842 and 4173483 (Qwen3-235B's best; TP + FP8 KV cache gave 1,411 in that job against 1,389 in 4171842, so the two nodes match within 2%). Means of 2–3 repeats. Mixtral with DP attention + FP8 KV cache + H200 settings beat its best setting by 4% in a later job (3,038 against 2,931 at 512), but stays below the 3,105 above; see section 5.

**How the workload changes the choice of configuration**

- For one busy Qwen3 copy, native FP8 weights raised throughput by 47.4% at TP1 and 8.2% at TP2. TP1 reached **8,130 tokens/s on one GPU**. The table above compares four-GPU settings. We did not measure four simultaneous FP8 copies at that load.
- With 256 requests spread across a node, TP4 led throughput. Among four replicas, hashing minimised p99 time to first token under uniform demand. With one hot prefix, bounded affinity gave the shortest p99 wait.
- With 25% long prompts, scheduling 8,192 tokens per step matched the 32,768 budget within 0.2% in completed requests/s and cut the p99 gap between short-response tokens by 46%.

**What we found**

- **CUDA graphs are by far the largest lever**: 1.7–7.4× on the fine-grained models and 1.1–3.4× on Mixtral, largest at low load. The gain shrinks as the load grows, because the cost they remove is fixed per step.
- **The FP8 KV cache is the only other lever that helps on three of the four models, and it works through memory, not speed**: +3–4% at 512 requests at once on Qwen3-30B-A3B and Mixtral, +6–11% with 16k-token prompts, +24% on Qwen3-235B, whose weights leave room for only 377 requests. It does not help gpt-oss-120b (−5%).
- **Where the experts live matters more than any kernel setting.** On one node EP never beats TP, and the coarse model loses more (Mixtral −17%, Qwen3 −1 to −7%). At high load one engine per GPU for attention, with the experts still sliced across the 4 GPUs (DP attention), gives Qwen3's best number, +10% over TP, and Qwen3-235B's (+5% over TP with the FP8 KV cache); Mixtral gains 10% from it at 1,024 requests at once.
- **The network is where it hurts.** Spreading EP over two nodes costs Qwen3 53–60% of its throughput per GPU and Mixtral 31–45%. The cost is a fixed latency of about 0.2 ms per exchange, two per MoE layer, not bytes: Qwen3 loses more because it has more layers and less work per step. With the training models (section 10), the same 0.2 ms per exchange predicted the two-node cost within 14% for every granularity g1 to g16 (8.4 ms predicted, 7.2–8.3 measured, no trend in g). Four nodes cost more than the model predicted (18.0–24.1 against 10.8–14.8 ms), because the latency per exchange doubles from 8 to 16 GPUs; there g16 costs 1.5–4.8 ms more per step than g4, confirmed by a repeat, the first sign of granularity in the network cost. Inside one node finer experts help EP: against sliced experts it loses 15% at g1 and 4% at g16 at 32 requests per GPU, following the load imbalance between GPUs.
- **Many levers do not help, and we kept the evidence**: vLLM's expert load balancing (−3% against EP), our load-aware placement (+2–4% over EP, still behind TP), FP8 weights under TP through our plugin (−13%), our GH200-tuned MoE kernel settings (−14% to +5% against vLLM's fallback, mostly slower), other attention kernels and prefill budgets.

![Every serving lever on every model](img/serve_matrix.svg)

## How we optimised

Each step was measured on its own against the previous one, in the same job, before it was kept. Solid boxes are what the best setting uses; dashed boxes were measured and rejected.

```mermaid
flowchart TD
    A["<b>Unoptimised vLLM</b><br/>eager mode, TP=4<br/>Qwen3 2,371 · Mixtral 2,521 · 235B 642<br/>at 512 requests at once"]
    B["<b>CUDA graphs</b> (vLLM's default)<br/>1.1× to 7.4×"]
    C["<b>Load: 512 to 1,024 requests at once</b><br/>+2–42% over 256"]
    D["<b>FP8 KV cache</b><br/>+3–4% · long prompts +6–11% · 235B +24%"]
    E{"Where do the<br/>experts live?"}
    F["<b>Qwen3-30B-A3B</b><br/>DP attention (+10%)<br/><b>5,133 tokens/s per GPU</b>"]
    G["<b>Mixtral-8x7B</b><br/>TP + graphs to batch 1,024<br/>+ H200 MoE kernel settings (+6%)<br/><b>3,105 tokens/s per GPU</b><br/>DP attention +4% more, later job"]
    H["<b>Qwen3-235B-A22B</b><br/>FP8 weights, DP attention (+5%)<br/><b>1,474 tokens/s per GPU</b>"]
    I["<b>gpt-oss-120b</b><br/>vLLM's defaults<br/><b>3,752 tokens/s per GPU</b>"]
    A --> B --> C --> D --> E
    E -->|"fine-grained,<br/>fits one GPU"| F
    E -->|"coarse"| G
    E -->|"too large for one GPU"| H
    E -->|"no lever helped"| I

    X1["Attention kernels, prefill budget<br/>default is best"]
    X2["FP8 / INT4 weights<br/>EP only, −1 to −9%<br/>our TP plugin −13%"]
    X3["EP on one node<br/>−1 to −17%"]
    X4["EPLB −3% · load-aware placement +2–4%<br/>both still behind TP"]
    X5["EP over 2 nodes<br/>−31 to −60%"]
    X6["Our GH200-tuned MoE kernel settings<br/>−14% to +5%"]
    B -.-> X1
    D -.-> X2
    E -.-> X3 -.-> X4
    X3 -.-> X5
    G -.-> X6

    classDef base fill:#f1f1f1,stroke:#8a8a8a,color:#191919
    classDef keep fill:#dbe9fa,stroke:#257de0,color:#191919
    classDef best fill:#257de0,stroke:#1a5fae,color:#ffffff
    classDef drop fill:#ffffff,stroke:#b9b9b9,color:#5c5c5c,stroke-dasharray:4 3
    class A base
    class B,C,D,E keep
    class F,G,H,I best
    class X1,X2,X3,X4,X5,X6 drop
```

## Setup

| Model | Parameters, total (active per token) | Experts | Weights on 4 GPUs | Layers × hidden size |
|---|---|---|---|---|
| Qwen3-30B-A3B | 30.5 B (3.3 B) | 128 of width 768, 8 per token | BF16, 61 GB | 48 × 2,048 |
| Mixtral-8x7B | 46.7 B (12.9 B) | 8 of width 14,336, 2 per token | BF16, 93 GB | 32 × 4,096 |
| gpt-oss-120b | 117 B (5.1 B) | 128 of width 2,880, 4 per token | MXFP4 | 36 × 2,880 |
| Qwen3-235B-A22B | 235 B (22 B) | 128 of width 1,536, 8 per token | FP8, 239 GB | 94 × 4,096 |

- **Metric:** generated tokens/s per GPU from `vllm bench serve` (vLLM 0.27.1), with median time per token and time to first token. 1,024 tokens in, 512 out, unless stated.
- **Load:** a fixed number of requests is kept in flight ("requests at once"). That many requests warm the server up, then twice that many are measured.
- **Repeats:** every point is the mean of 2 repeats with different prompts, 3 in the later jobs. Settings compared in one chart ran in the same job on the same node, so the comparison does not carry node-to-node variance. Run-to-run noise is about ±3% (see [Measurement notes](#measurement-notes)).
- **Prompts:** random tokens in the first jobs, then chunks of War and Peace cut with each model's tokenizer ("real text"), since random tokens may not route to experts like real text.
- **Reference:** "vLLM defaults" means TP=4 with CUDA graphs; every lever is compared with it unless stated. "Unoptimised" is the same server in eager mode.
- **Harness:** `bench/serve/sweep.sh` runs several settings per job on the preemptable partition, resumes after preemption, and records failed points; see `bench/README.md`.

## 1. CUDA graphs

The unoptimised server runs every layer as separate Python calls ("eager"). With CUDA graphs the whole forward pass is recorded once and replayed. Random-token prompts.

![Generated tokens/s per GPU without optimisations and with CUDA graphs](img/serve_cudagraph.svg)

| Model | Requests at once | Unoptimised | CUDA graphs | Gain | Median time per token |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | 32 | 177 | 1,034 | 5.8× | 45 ms → 7 ms |
| Qwen3-30B-A3B | 256 | 1,341 | 3,658 | 2.7× | 45 ms → 16 ms |
| Mixtral-8x7B | 32 | 273 | 710 | 2.6× | 28 ms → 10 ms |
| Mixtral-8x7B | 256 | 1,588 | 2,349 | 1.5× | 37 ms → 25 ms |

- The unoptimised Qwen3 server takes 45 ms per token whether it serves 32 or 256 requests, so it is limited by software overhead, not by the GPUs.
- The gain is larger for Qwen3, which has more layers (48 against 32) and many small experts.
- On real-text prompts, measured later in jobs 4101746 and 4101748, the gain is 7.5× and 3.4× for Qwen3 and 3.4× and 1.5× for Mixtral (see [Unoptimised and best numbers](#unoptimised-and-best-numbers)).
- Every later comparison is made on top of CUDA graphs.

### CUDA graphs above batch 512

vLLM records CUDA graphs only up to batch 512 by default; a step with more requests runs without graphs. That is why Qwen3 dropped 18% from 512 to 1,024 requests at once (see [Load](#2-load-how-many-requests-at-once)), while gpt-oss-120b, for which vLLM raises the limit to 1,024 on its own, did not. Setting `--max-cudagraph-capture-size 1024` (lever `cg1024`), Qwen3-30B-A3B in job 4115844 and Mixtral-8x7B in job 4115845, 3 repeats:

![Tokens/s per GPU with CUDA graphs up to batch 512 and 1,024, both models](img/serve_cg1024.svg)

Qwen3-30B-A3B:


| Requests at once | Graphs up to 512 | Up to 1,024 | + FP8 KV cache | Median time per token, 512 → 1,024 | Time to first token, median, 512 → 1,024 |
|---|---|---|---|---|---|
| 512 | 4,200 | 4,103 (−2%) | 4,061 | 26 → 26 ms | 2.3 → 2.3 s |
| 1,024 | 3,410 | 4,183 (+23%) | 4,188 | 68 → 50 ms | 1.4 → 4.3 s |

- **Graphs up to 1,024 recover the drop at 1,024 requests at once**: +23%, and the time per token falls from 68 to 50 ms.
- **But there is no new peak.** With graphs, 1,024 requests at once give the same throughput as 512 (4,183 against 4,200): the GPUs are already saturated at 512, so the curve flattens instead of rising. Qwen3's best with TP stays 4,484 (job 4108481).
- **Recording graphs up to 1,024 costs nothing at 512** (−2%, inside the 6% spread of the repeats) and about 90 s more at server start (185 s against 96 s).
- **The FP8 KV cache gave nothing in this job**: −1% at 512 and 0% at 1,024, against +4% at 512 in job 4108481. Its gain at the peak is smaller than we stated, or within the noise between jobs.
- The median wait for the first token at 1,024 rises from 1.4 s to 4.3 s with graphs, although throughput is higher. Not explained yet.
- At 1,024 without graphs, 2 of 2,048 requests failed in the first repeat.

Mixtral-8x7B, job 4115845, 3 repeats:

| Requests at once | Graphs up to 512 | Up to 1,024 | + FP8 KV cache | Median time per token, 512 → 1,024 | Time to first token, median, 512 → 1,024 |
|---|---|---|---|---|---|
| 512 | 2,810 | 2,787 (−1%) | 2,852 | 43 → 42 ms | 1.1 → 1.1 s |
| 1,024 | 2,859 | 2,954 (+3%) | 2,907 | 69 → 78 ms | 9.7 → 2.5 s |

- **Mixtral gains little (+3%)**: unlike Qwen3 it did not drop at 1,024 without graphs (see [Load](#2-load-how-many-requests-at-once)), so there is little to recover. 2,954 was Mixtral's best at the time, 4% above the earlier peak of 2,843.
- The wait for the first token moves the opposite way to Qwen3: at 1,024 it falls from 9.7 s to 2.5 s with graphs. Neither direction is explained.
- No request failed.

## 2. Load: how many requests at once

One server per model, TP=4 with CUDA graphs, real-text prompts, from 32 to 1,024 requests at once. The gpt-oss-120b numbers are in [Larger models](#9-larger-models).

![Tokens/s per GPU and median time per token against the number of requests at once](img/serve_batching.svg)

| Requests at once | Qwen3 tokens/s per GPU | Qwen3 time per token | Qwen3 first token, p99 | Mixtral tokens/s per GPU | Mixtral time per token | Mixtral first token, p99 |
|---|---|---|---|---|---|---|
| 32 | 1,155 | 6 ms | 0.4 s | 728 | 10 ms | 0.7 s |
| 64 | 1,874 | 8 ms | 0.7 s | 1,206 | 12 ms | 1.5 s |
| 128 | 2,897 | 10 ms | 1.4 s | 1,772 | 17 ms | 2.8 s |
| 256 | 3,881 | 15 ms | 2.7 s | 2,369 | 25 ms | 5.6 s |
| 512 | 4,182 | 26 ms | 5.4 s | 2,795 | 43 ms | 11.3 s |
| 1,024 | 3,410 | 68 ms | 11.9 s | 2,820 | 75 ms | 23.9 s |

- **256 requests at once is the operating point we use**: each doubling up to 256 adds 34–66% throughput; from 256 to 512 it adds 8% (Qwen3) or 18% (Mixtral) and doubles the waiting time.
- The Qwen3 number at 512 is not reliable: the repeats gave 4,498 and 3,866. All other points agree within 3%. It was measured again with 3 repeats, see [Peak throughput](#peak-throughput-with-the-fp8-kv-cache).
- At 1,024 Qwen3 loses 18% against 512 while Mixtral stays level. Not explained.
- At 1,024 a few requests failed in the first repeat with dropped connections (8 of 2,048 for Qwen3, 22 of 2,048 for Mixtral). The server logs show no error.
- From 512 requests at once the prompts are reused within a run (758 prompts for Qwen3, 838 for Mixtral); prefix caching is off, so a repeated prompt costs the same.
- Qwen3 is 55–64% faster than Mixtral up to 256 requests at once. The models differ in more than expert size, so this is not a pure granularity comparison.

### Peak throughput with the FP8 KV cache

256 and 512 requests at once, with and without the FP8 KV cache, 3 repeats each, both servers in one job (4108481). This repeats the noisy 512 point above and tests the best setting at the load where throughput peaks.

![Tokens/s per GPU at 256 and 512 requests at once, with and without the FP8 KV cache](img/serve_peak.svg)

Qwen3-30B-A3B:

| Requests at once | CUDA graphs | + FP8 KV cache | Gain | Median time per token | Time to first token, median | Time to first token, p99 |
|---|---|---|---|---|---|---|
| 256 | 3,888 | 4,051 | +4% | 15 ms | 0.4 s | 2.7 s |
| 512 | 4,293 | 4,484 | +4% | 24 ms | 2.3 s | 5.4 s |

Latency columns are with the FP8 KV cache.

- **4,484 tokens/s per GPU is Qwen3's best with TP**: CUDA graphs, FP8 KV cache, 512 requests at once. DP attention later reached 5,133 (see [Final numbers](#final-numbers)).
- **The FP8 KV cache gain is now confirmed**: +4% at both loads, ahead in all 6 paired repeats. At 256 it has now gained in three separate jobs (+4.5%, +3.7% together with the larger prefill budget, +4.2%).
- **Going from 256 to 512 requests at once adds 10%** and costs latency: the median wait for the first token goes from 0.4 s to 2.3 s and the time per token from 15 ms to 24 ms.
- The 512 point is still the noisiest: its three repeats span 9% without the FP8 KV cache (4,093 to 4,479) and 6% with it. At 256 they span 3%.

Mixtral-8x7B (job 4108485):

| Requests at once | CUDA graphs | + FP8 KV cache | Gain | Median time per token | Time to first token, median | Time to first token, p99 |
|---|---|---|---|---|---|---|
| 256 | 2,353 | 2,424 | +3% | 25 ms | 0.8 s | 5.6 s |
| 512 | 2,769 | 2,843 | +3% | 42 ms | 1.3 s | 11.4 s |

- **2,843 tokens/s per GPU at 512**, with the same setting as Qwen3's. Mixtral's final best is 3,105 at 1,024 requests at once (see [Final numbers](#final-numbers)).
- **The +3% is real**: ahead in all 6 paired repeats, and the repeats agree within 2%. Earlier it was inside the noise.
- 512 requests at once adds 18% over 256 and doubles the p99 wait for the first token.

## 3. Precision: KV cache and weights

### Qwen3-30B-A3B

Each setting on its own against TP with CUDA graphs in the same job (1,170 tokens/s per GPU at 32 requests at once, 3,894 at 256). Real-text prompts.

![Change in tokens/s per GPU for each serving setting on Qwen3-30B-A3B](img/serve_levers.svg)

| Setting | 32 at once | vs reference | 256 at once | vs reference | Weights on disk |
|---|---|---|---|---|---|
| Reference (TP, BF16) | 1,170 | – | 3,894 | – | 61 GB |
| FP8 KV cache | 1,163 | −1% | 4,068 | +4% | 61 GB |
| EP, BF16 weights | 1,089 | −7% | 3,625 | −7% | 61 GB |
| EP + FP8 weights (`Qwen/Qwen3-30B-A3B-FP8`) | 1,224 | +5% | 3,843 | −1% | 32 GB |
| EP + INT4 weights (`RedHatAI/Qwen3-30B-A3B-quantized.w4a16`) | 1,193 | +2% | 3,562 | −9% | 17 GB |

- **The FP8 KV cache is the only setting here that gains: 4,068 tokens/s per GPU.** Both repeats gain (+4.7% and +4.3%). It makes no difference at 32 requests at once.
- **Quantised weights cannot be cut four ways.** Both checkpoints store their scaling factors in blocks of 128 along the expert width. TP=4 cuts Qwen3's 768-wide experts into slices of 192, which is not a multiple of 128, and vLLM refuses to load the model (smoke job 4088248, logs kept). EP keeps experts whole, so it is the only way to serve these checkpoints on 4 GPUs.
- **FP8 weights are faster than BF16 in the same EP layout** (+12% at 32, +6% at 256), but EP costs 7%, so against the TP reference the net is +5% and −1%.
- **INT4 weights are not faster than FP8** at either load. They only save memory.
- Output quality of the quantised checkpoints was not measured.

#### FP8 weights under TP=4 through our plugin

Our vLLM plugin (lever `fp8tp`, `bench/serve/overlay/`) backports the fix from vLLM `main`: the 128×128 scale blocks are split into 64×64 blocks, which divide the 192-wide slices exactly, so no precision is lost. It needs vLLM's Triton MoE kernel. Job 4115850, 3 repeats:

![Change in tokens/s per GPU for FP8 weights under TP and EP, Qwen3](img/serve_fp8tp.svg)

| Setting | 256 at once | 512 at once | MoE kernel |
|---|---|---|---|
| BF16, TP | 3,897 | 4,427 | Triton, default settings |
| FP8 weights, TP (our plugin) | 3,326 (−15%) | 3,840 (−13%) | Triton, 64×64 blocks, default settings |
| FP8 weights, TP + FP8 KV cache | 3,427 (−12%) | 3,932 (−11%) | same |
| FP8 weights, EP | 3,837 (−2%) | 4,300 (−3%) | FlashInfer CUTLASS |

- **The model loads and answers coherently under TP=4**, which vLLM 0.27.1 refuses to do.
- **But it is 13–15% slower than BF16.** The Triton kernel with 64×64 blocks and untuned settings is slower than both the BF16 kernel and the FlashInfer CUTLASS kernel vLLM picks for FP8 under EP. The fix makes FP8 under TP possible, not fast.
- The 512 repeats spread by up to 15% (BF16 4,195–4,631), so differences of a few percent at 512 are not reliable.

### Mixtral-8x7B

No released FP8 or INT4 checkpoint was found, so only the FP8 KV cache is tested. Reference in the same job: 726 tokens/s per GPU at 32 requests at once, 2,352 at 256.

![Change in tokens/s per GPU for each serving setting on Mixtral-8x7B](img/serve_levers_mixtral.svg)

| Setting | 32 at once | vs reference | 256 at once | vs reference |
|---|---|---|---|---|
| Reference (TP, BF16) | 726 | – | 2,352 | – |
| FP8 KV cache | 674 | −7% | 2,418 | +3% |

- **The FP8 KV cache gains 3% at 256 requests at once**, in both repeats (+3.1% and +2.6%). That is at the edge of the run-to-run noise, and smaller than on Qwen3 (+4%).
- The −7% at 32 comes from one slow repeat (611 and 736 against 720 and 731), so it is not a reliable loss.

## 4. Long prompts

Prompts of 16,384 tokens instead of 1,024, still 512 out, TP=4 with CUDA graphs: Qwen3-30B-A3B in job 4113447, Mixtral-8x7B in job 4139688. Real text: 47 (Qwen3) and 52 (Mixtral) different chunks of War and Peace, reused within a run (prefix caching is off, so a repeated prompt costs the same).

Qwen3-30B-A3B:

![Change in tokens/s per GPU for each setting with 16,384-token prompts](img/serve_long.svg)

| Setting | 32 at once | 256 at once | First token, median at 256 | Time per token, median at 256 | Requests that fit in the KV cache |
|---|---|---|---|---|---|
| TP, BF16 KV cache | 370 | 444 | 20.0 s | 96 ms | 179 |
| FP8 KV cache | 400 (+8%) | 492 (+11%) | 2.2 s | 113 ms | 358 |
| Prefill budget 32,768 | 383 (+4%) | 456 (+3%) | 16.8 s | 94 ms | 175 |

- **The FP8 KV cache matters much more with long prompts**: +11% at 256 requests at once against +4% with 1,024-token prompts. The repeats agree within 0.3%.
- **The reason is memory, not speed.** With a BF16 cache only 179 requests of 17,024 tokens fit, so at 256 requests at once about 77 wait in a queue, and the median wait for the first token is 20 s. The FP8 cache holds 358, so every request is admitted at once: the wait falls to 2.2 s and more requests decode together (time per token 96 → 113 ms).
- **A larger prefill budget barely helps** (+3–4%). At 32 requests at once it triples the median wait for the first token (0.8 s → 2.9 s), because each step now reads two whole prompts before generating.
- Throughput is 9× lower than with 1,024-token prompts (444 against 3,909 at 256 requests at once), because each request now carries 16 times more prompt. Counted in prompt tokens, the server reads about 14,000 tokens/s per GPU.

Mixtral-8x7B:

![Change in tokens/s per GPU for each setting with 16,384-token prompts, Mixtral](img/serve_long_mixtral.svg)

| Setting | 32 at once | 256 at once | First token, median at 256 | Time per token, median at 256 | Requests that fit in the KV cache |
|---|---|---|---|---|---|
| TP, BF16 KV cache | 218 | 263 | 63.5 s | 115 ms | 123 |
| FP8 KV cache | 226 (+4%) | 280 (+6%) | 4.9 s | 202 ms | 246 |
| Prefill budget 32,768 | 219 (+0%) | 264 (+1%) | 64.6 s | 108 ms | 119 |

- **Same pattern as Qwen3, stronger on latency.** Mixtral's weights take more memory (93 GB against 61 GB) and each token needs more cache (32 layers × 8 KV heads against 48 × 4), so a BF16 cache holds only 123 long requests, so at 256 requests at once more than half wait, and the median first token takes 63 s. The FP8 cache fits 246: the wait falls to 4.9 s and throughput rises 6%.
- More requests decoding together nearly doubles the time per token (115 → 202 ms), which is why throughput gains only 6% while the wait falls 13-fold.
- A larger prefill budget changes nothing at 256 and triples the first-token wait at 32 (1.2 s → 3.4 s), as on Qwen3.
- Mixtral is 41% slower than Qwen3 here (263 against 444), close to the gap with short prompts (2,377 against 3,921, 39%).
- The two points at 32 requests at once from the stopped job 4113448 (217 and 219) match this job's (218 and 218).

## 5. Where the experts live: TP, EP and one engine per GPU

### TP against EP

With tensor parallelism (TP) every expert is cut into 4 slices, one per GPU. With expert parallelism (EP) each GPU holds whole experts: 32 of Qwen3's 128, or 2 of Mixtral's 8. On one node vLLM already has every token on every GPU, so EP sends no tokens between GPUs.

![Generated tokens/s per GPU with TP and with EP, real-text prompts](img/serve_tp_ep.svg)

Change in tokens/s per GPU when EP replaces TP:

| Model | Requests at once | Unoptimised, random prompts | CUDA graphs, random prompts | CUDA graphs, real text |
|---|---|---|---|---|
| Qwen3-30B-A3B | 32 | −7% | −1% | −6% |
| Qwen3-30B-A3B | 256 | −10% | −9% | −7% |
| Mixtral-8x7B | 32 | 0% | −15% | −8% |
| Mixtral-8x7B | 256 | −12% | −22% | −17% |

- **EP never beats TP on one node.** At 256 requests at once the coarse model loses about twice as much as the fine one (17% against 7% on real text).
- Random-token prompts overstated the cost for Mixtral (22% against 17%), so the later runs use real text.
- A third job measured Qwen3 again on another node: −7% at both loads.
- Repeats agree within 3% for most points and 7% at worst.

**Why EP is slower is not explained.** We expected one GPU to be busier than the others. Power and utilisation per GPU, sampled every 2 to 4 seconds during the EP runs at 256 requests at once, show no such GPU:

| Model | Mode | Utilisation, GPU 0–3 | Power, GPU 0–3 |
|---|---|---|---|
| Qwen3-30B-A3B | TP | 100 / 100 / 99 / 100% | 466 / 460 / 463 / 477 W |
| Qwen3-30B-A3B | EP | 94 / 93 / 98 / 98% | 454 / 440 / 447 / 457 W |
| Mixtral-8x7B | TP | 100 / 100 / 100 / 100% | 499 / 513 / 507 / 486 W |
| Mixtral-8x7B | EP | 100 / 100 / 100 / 100% | 507 / 520 / 515 / 489 W |

This rules out one group of experts being busier throughout. It cannot show a load that moves between GPUs from one 15–30 ms step to the next.

### Is uneven expert load the cost of EP?

vLLM can replace the router with uniformly random experts (`VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random`, lever `uniform`). Every expert then gets the same load on average, so if EP lost to TP only because some GPUs' experts are busier, the gap should close. The text becomes meaningless, but every request still generates its 512 tokens, so the cost is measured correctly. Jobs 4115846 (Qwen3) and 4115847 (Mixtral), real-text prompts, 2 repeats:

![Change in tokens/s per GPU against TP for uniform routing and four engines, Qwen3](img/serve_uniform.svg)

![Change in tokens/s per GPU against TP for uniform routing and four engines, Mixtral](img/serve_uniform_mixtral.svg)

| Model | Routing | TP, 256 at once | EP, 256 at once | EP against TP |
|---|---|---|---|---|
| Qwen3-30B-A3B | real | 3,921 | 3,646 | −7% |
| Qwen3-30B-A3B | uniform | 3,608 | 3,456 | −4% |
| Mixtral-8x7B | real | 2,377 | 1,970 | −17% |
| Mixtral-8x7B | uniform | 2,380 | 1,996 | −16% |

- **The skew of real routing is not the main cost of EP.** With routing that is even on average, EP still loses 4% on Qwen3 and 16% on Mixtral. On Qwen3, even routing closes about 3 of the 7 points; on Mixtral, whose load is already fairly even (0.88), it closes none.
- **But even routing is uneven step by step.** Each decode step draws its experts at random, so the busiest GPU still gets more than the mean: 4.4% on Qwen3 and 8.5% on Mixtral at 256 requests at once (24% for Mixtral at 32; simulated as in [section 10](#10-granularity-sweep-with-the-training-models), where this imbalance explains EP's penalty across g1–g16). That could account for all of Qwen3's remaining 4% and about half of Mixtral's 16%. Coarse experts are hit harder because a step has fewer token-expert pairs to average over.
- **Uniform routing slows Qwen3 itself**: −8% with TP at 256 requests at once and −24% at 32. A likely reason, not yet checked: real routing sends a batch's tokens to fewer distinct experts than random routing, so fewer expert weights are read per step. Mixtral, where a batch touches all 8 experts either way, is unaffected.
- What remains is how EP splits the work: with TP each GPU runs a slice of every expert, with EP whole experts on a quarter of the GPUs. Both run vLLM's Triton MoE kernel with untuned settings (see [Kernels](#moe-kernel-settings-vllm-has-none-for-gh200)), so part of the gap may come from those settings fitting one shape better than the other.

### Expert load balancing (EPLB)

vLLM can measure the load on each GPU's experts and move experts between GPUs to even it out (`--enable-eplb`). Qwen3-30B-A3B, job 4113371, all settings with CUDA graphs, real-text prompts, 2 repeats:

![Change in tokens/s per GPU against TP for EP settings, Qwen3](img/serve_eplb.svg)

| Setting | 32 at once | 256 at once | vs TP at 256 | vs EP at 256 | vLLM's balance figure |
|---|---|---|---|---|---|
| TP | 1,171 | 3,909 | – | – | – |
| EP | 1,086 | 3,636 | −7% | – | – |
| EP, round-robin flag | 1,092 | 3,640 | −7% | 0% | – |
| EP, balance logged only | 1,051 | 3,604 | −8% | −1% | 0.59 |
| EP + EPLB, experts moved every 500 steps | 1,008 | 3,518 | −10% | −3% | 0.70 |

- **EPLB makes EP slower, not faster.** It moved experts 10 times during the run, and vLLM's balance figure rose from 0.59 to 0.70 (up to 0.84 late in the run), yet throughput fell 3% at 256 requests at once and 7% at 32. Evening out the load either does not matter here or costs more than it saves.
- **The round-robin flag does nothing for our models.** `--expert-placement-strategy round_robin` falls back to the default placement unless the model has expert groups; vLLM warns about it in the server log. The two runs agree within 0.2%, which is a useful check of the noise.
- **Logging the balance alone costs 1–3%.**
- vLLM 0.27.1 computes its balance figure across layers rather than across GPUs (fixed on vLLM `main`), so 0.59 and 0.70 are not "busiest GPU against average". Our plugin logs the corrected figure next to vLLM's: in job 4115846 the median is 0.71 corrected against 0.60 from vLLM's formula. So the busiest GPU carries about 1.4× the average expert load, not 1.7×.

Mixtral-8x7B, job 4113372, same settings:

![Change in tokens/s per GPU against TP for EP settings, Mixtral](img/serve_eplb_mixtral.svg)

| Setting | 32 at once | 256 at once | vs TP at 256 | vs EP at 256 |
|---|---|---|---|---|
| TP | 724 | 2,360 | – | – |
| EP | 666 | 1,976 | −16% | – |
| EP, round-robin flag | 646 | 1,977 | −16% | 0% |
| EP, balance logged only | 664 | 1,963 | −17% | −1% |
| EP + EPLB, experts moved every 500 steps | 626 | 1,956 | −17% | −1% |

- **Same result as Qwen3: EPLB does not recover the cost of EP.** It moved experts 11 times; at 256 requests at once throughput is level with plain EP, and EP stays 16% behind TP, as in the earlier jobs (−17%).
- vLLM's balance figure did not improve: median 0.79 with the balance only logged, 0.74 with EPLB, over the steps with at least 100 tokens. With 8 experts on 4 GPUs and no spare copies, EPLB can only swap whole experts between GPUs, which leaves it little to work with.
- The 32-requests point for EPLB is noisy (597 and 655).
- All five settings give the same greedy text, so EP and EPLB do not change the model's output.
- Corrected balance figure for Mixtral (job 4115847): median 0.88 (vLLM's formula 0.81). Mixtral's load is much more even than Qwen3's.

### Load-aware expert placement (ours)

Our plugin recorded the load of every expert in every layer during job 4115846 (`results/logs/load-4115846_*.jsonl`, 108 snapshots). `bench/serve/make_placement.py` assigns experts to GPUs per layer, busiest first onto the least loaded GPU, then swaps pairs. It is fitted on half the snapshots and scored on the other half:

| Model | vLLM's placement (experts 0–31 on GPU 0, …) | Round robin | Our placement, fitted | Our placement, unseen steps |
|---|---|---|---|---|
| Qwen3-30B-A3B | 0.72 | 0.73 | 1.00 | 0.94 |
| Mixtral-8x7B | 0.92 | 0.91 | 0.96 | 0.95 |

Figures are average load per GPU over the busiest GPU's load (1 = perfectly even). On the load from another Qwen3 job with different prompts (job 4130978), the map scores 0.93 against 0.72, so it captures how the model routes, not one run's prompts. The uniform-routing result bounds what placement can give: at most about 3 of EP's 7 points on Qwen3, and nothing on Mixtral, so we served only Qwen3 with the maps.

**Serving with the maps** (job 4143538, levers `placerr` and `placegreedy`, our plugin loads the map into vLLM's expert map at start-up; 3 repeats):

![Qwen3: load-aware placement](img/serve_place.svg)

| Setting | 32 requests at once | 256 requests at once |
|---|---|---|
| TP | 1,177 | 3,909 |
| EP, vLLM's placement | 1,081 (−8%) | 3,651 (−7%) |
| EP, round robin | 1,101 (−6%) | 3,655 (−6%) |
| EP, load-aware placement | 1,123 (−5%) | 3,715 (−5%) |

- **The load-aware map lifts EP by 4% at 32 and 2% at 256 requests at once**, about what uniform routing predicted, and the repeats do not overlap at either load (1,118–1,130 against 1,067–1,089; 3,696–3,746 against 3,602–3,703).
- **EP still trails TP by 5%.** With experts perfectly placed the rest of EP's cost is the all-to-all and the smaller per-GPU expert GEMMs, not uneven load.
- Round robin, which ignores load, does nothing at 256. The gain comes from the load data, not from mixing experts.
- Text stays coherent with both maps.

<a id="four-engines-with-an-all-to-all-dp--ep"></a>

### One engine per GPU (DP attention, and DP + EP)

vLLM's `--data-parallel-size` runs one engine per GPU: each engine schedules its own requests, keeps its own KV cache and computes attention for them alone, so attention needs no communication. The MoE layers stay shared by all engines: every layer gathers all engines' tokens on every GPU and reduce-scatters the results (vLLM's `AgRsAll2AllManager`). Lever `dp` keeps the experts sliced across the 4 GPUs as in TP (shape `E=128,N=192`, 16.4 GiB of weights per GPU, not a full copy); `dp,ep` places them whole as in EP. Both move the same tokens, so the two differ only in how the experts are split. First measured in the uniform-routing jobs (4115846 for Qwen3, 4115847 for Mixtral):

| Setting | Qwen3, 32 at once | Qwen3, 256 at once | Mixtral, 32 at once | Mixtral, 256 at once |
|---|---|---|---|---|
| TP | 1,171 | 3,921 | 727 | 2,377 |
| EP (default, every token on every GPU) | 1,074 (−8%) | 3,646 (−7%) | 672 (−8%) | 1,970 (−17%) |
| DP attention + EP | 762 (−35%) | 3,722 (−5%) | 571 (−21%) | 1,944 (−18%) |
| DP attention, experts sliced | 800 (−32%) | 3,964 (+1%) | not run | not run |

- **At high load DP attention + EP costs no more than vLLM's default EP** (Qwen3 +2%, Mixtral −1% against it), and still loses to TP.
- **At low load every DP setting loses about a third**: each engine serves only 8 requests, so attention runs on small batches.
- **DP attention with sliced experts matches TP at 256 requests at once** (+1%). We first skipped it for Mixtral, wrongly believing it needed a full copy of the model per GPU; it needs only a quarter, as TP does.

Mixtral with DP attention, run later at high load (job 4174778, 3 repeats, real text, against TP with CUDA graphs in the same job):

| Setting | 512 at once | 1,024 at once | Median time per token at 1,024 |
|---|---|---|---|
| TP (vLLM defaults) | 2,730 | 2,719 | 73.8 ms |
| TP + graphs to 1,024 + FP8 KV cache + H200 settings (the best setting so far) | 2,931 (+7%) | 2,893 (+6%) | 69.8 ms |
| DP attention, experts sliced | 2,748 (+1%) | 2,991 (+10%) | 73.4 ms |
| DP attention + FP8 KV cache | 2,837 (+4%) | **3,004 (+10%)** | 69.4 ms |
| DP attention + FP8 KV cache + H200 settings | **3,038 (+11%)** | 2,990 (+10%) | 68.1 ms |

- **DP attention helps Mixtral too**: +10% at 1,024 requests at once, and with the FP8 KV cache and H200 settings +4% over the previous best setting at 512 (3,038 against 2,931). Unlike EP, it keeps the experts sliced, so the coarse experts are not imbalanced across GPUs.
- At 1,024 requests at once the previous best setting gave 2,893 here and 3,105 in job 4156080 (TP: 2,719 against 2,859), so that load varies by 5–7% between runs; none of the DP settings reach 3,105, which stays Mixtral's best number.
- With DP the median time to first token at 256 requests at once rises (Mixtral 0.8 s → 2.6 s).

![TP against one engine per GPU at 128 to 512 requests at once](img/serve_dp.svg)

**At higher load DP attention wins for Qwen3** (jobs 4144953 and 4144954, 3 repeats, all settings in the same job per model):

| Setting | Qwen3, 128 at once | 256 | 512 | Mixtral, 128 at once | 256 | 512 |
|---|---|---|---|---|---|---|
| TP | 2,895 | 3,838 | 4,569 | 1,775 | 2,359 | 2,777 |
| DP attention, experts sliced | 2,698 (−7%) | 3,911 (+2%) | 5,013 (+10%) | not run | not run | not run |
| DP attention + EP | 2,487 (−14%) | 3,740 (−3%) | 4,828 (+6%) | 1,494 (−16%) | 1,967 (−17%) | 2,346 (−16%) |

- **Qwen3 crosses over between 256 and 512 requests at once.** With 128 requests per engine attention runs on large enough batches per GPU, and DP attention avoids TP's two all-reduces per layer in attention; the MoE exchange it adds costs less (likely, not measured separately).
- **Sliced experts beat whole experts under the same exchange** (5,013 against 4,828 at 512, −4% for EP): a clean TP-against-EP comparison for the experts alone, since both settings move the same tokens.
- **Mixtral never crosses over.** Its 4 engines + EP lose 16–17% at every load, as plain EP did. A likely reason is that its few large experts already keep TP's GEMMs efficient, while the exchange carries 4,096-wide activations (not checked).

## 6. EP over two nodes

The research question is when the network starts to dominate. Lever `dp,ep` with `NODES=2` runs 8 engines on 2 nodes, the experts spread over all 8 GPUs, so every MoE layer exchanges tokens over Slingshot. The second node runs headless engines (`--headless --data-parallel-start-rank 4`). Compared with the one-node runs above at the same requests per engine (jobs 4156069 and 4156070, 3 repeats):

![EP over one node and two nodes](img/serve_nodes.svg)

| Model | Requests per engine | 1 node (4 GPUs) | 2 nodes (8 GPUs) | Change | Median time per token, 1 → 2 nodes |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | 32 | 2,487 | 1,067 | −57% | 11.3 → 26.9 ms |
| Qwen3-30B-A3B | 64 | 3,740 | 1,482 | −60% | 15.3 → 39.2 ms |
| Qwen3-30B-A3B | 128 | 4,828 | 2,289 | −53% | 23.8 → 51.6 ms |
| Mixtral-8x7B | 32 | 1,494 | 815 | −45% | 17.5 → 33.5 ms |
| Mixtral-8x7B | 64 | 1,967 | 1,213 | −38% | 27.5 → 45.7 ms |
| Mixtral-8x7B | 128 | 2,346 | 1,613 | −31% | 49.5 → 71.2 ms |

- **Crossing the network halves Qwen3's throughput per GPU and costs Mixtral a third.**
- **Mixtral's loss shrinks with load** (−45% → −31%): larger batches give each GPU more expert work to hide the exchange behind. Qwen3's stays above 50%.
- **vLLM's exchange is not a sparse all-to-all.** The logs show `AgRsAll2AllManager`: every GPU gathers all tokens from all 8 engines, then the results are reduce-scattered, so traffic does not shrink with top-k routing. DeepEP and pplx-style kernels send each token only to its experts' GPUs, but need NVSHMEM over InfiniBand (IBGDA), which Slingshot does not offer. These numbers are what vLLM gets on Clariden today.
- No failed requests; one server start per job (232 s and 185 s for 8 engines).

### What the network costs: a latency per exchange, not bytes

`theory/serve_comm.py` models the extra time per decode step on 2 nodes. vLLM's exchange gathers every token's hidden vector (BF16) on every GPU and reduce-scatters the outputs, so per MoE layer a GPU receives and sends 2 × 2h bytes for every token on the other node; at the measured 40 GB/s per GPU between nodes (`results/logs/a2a-*.out`) that is the "bytes" model. Adding one fitted latency per inter-node exchange, two exchanges per MoE layer, gives the second model:

![Measured extra time per step against the bytes model and the latency model](img/serve_comm_fit.svg)

| Model | Requests per engine | Measured, ms per step | Bytes only | 0.21 ms per exchange + bytes |
|---|---|---|---|---|
| Qwen3-30B-A3B | 32 | 15.6 | 1.3 | 21.6 |
| Qwen3-30B-A3B | 64 | 23.9 | 2.5 | 22.8 |
| Qwen3-30B-A3B | 128 | 27.9 | 5.0 | 25.3 |
| Mixtral-8x7B | 32 | 16.0 | 1.7 | 15.2 |
| Mixtral-8x7B | 64 | 18.2 | 3.3 | 16.9 |
| Mixtral-8x7B | 128 | 21.7 | 6.7 | 20.2 |

- **Bytes explain at most a third of the cost** (8–31%). One parameter, 0.21 ms per inter-node exchange, plus the bytes reproduces five of the six points within 10%; it overestimates Qwen3 at 32 requests per engine (21.6 against 15.6 ms).
- **So Qwen3 loses more than Mixtral because it has more MoE layers** (48 against 32, so 96 against 64 exchanges per step) **and less work per step to hide them behind**, not because it moves more data: it moves fewer bytes per step (201 against 268 MB at 128 requests per engine). Our first explanation, about 3× more bytes per unit of work for Qwen3, is correct arithmetic but not the cause.
- 0.21 ms is far above the network's raw latency (a few µs), so it likely includes the collectives' synchronisation across 8 engines and the step-to-step lockstep vLLM imposes on DP engines (not profiled).
- Whether granularity matters at all, once layers and work per token are fixed, is what the sweep in [section 10](#10-granularity-sweep-with-the-training-models) tests.

## 7. Kernels

### Attention backends

vLLM can compute attention with different kernels. The default it picks here is FlashAttention; the container also offers FlashInfer and a Triton kernel. Each is compared with the default in the same job (4108474), TP=4 with CUDA graphs, real-text prompts. The server logs confirm which kernel each server used.

![Change in tokens/s per GPU for each attention kernel on Qwen3-30B-A3B](img/serve_attn.svg)

Qwen3-30B-A3B:

| Kernel | 32 at once | vs default | 256 at once | vs default | Median time per token at 256 |
|---|---|---|---|---|---|
| FlashAttention (default) | 1,164 | – | 3,886 | – | 15 ms |
| FlashInfer | 1,102 | −5% | 3,865 | −1% | 15 ms |
| Triton | 1,144 | −2% | 3,696 | −5% | 16 ms |

- **The default is the fastest, so there is nothing to gain here.**
- FlashInfer is 5% slower at 32 requests at once in both repeats (1,104 and 1,101 against 1,164 and 1,163) and level at 256.
- Triton is level at 32 and 5% slower at 256 in both repeats.
- Servers with a non-default kernel took about 200 s to start against 110 s.

Mixtral-8x7B (job 4108475):

![Change in tokens/s per GPU for each attention kernel on Mixtral-8x7B](img/serve_attn_mixtral.svg)

| Kernel | 32 at once | vs default | 256 at once | vs default | Median time per token at 256 |
|---|---|---|---|---|---|
| FlashAttention (default) | 714 | – | 2,385 | – | 25 ms |
| FlashInfer | 650 | −9% | 2,364 | −1% | 25 ms |
| Triton | 662 | −7% | 2,358 | −1% | 25 ms |

- **No kernel beats the default on Mixtral either.** At 256 requests at once all three are within 1%.
- The losses at 32 come from a slow first repeat (581 and 601 against 718 and 724 in the second), see [First repeats are slower](#first-repeats-are-slower). The second repeats are within 2% of the default.

gpt-oss-120b offers only FlashAttention and Triton in this container; not tested.

### MoE kernel settings: vLLM has none for GH200

Every server log for BF16 weights says `Using default MoE config. Performance might be sub-optimal!`. vLLM's Triton MoE kernel reads tuned block sizes from a file per expert shape and GPU, and ships files for H100, H200 and others, but none for the GH200 at our shapes: `E=128,N=192` (Qwen3 TP=4), `E=32,N=768` (Qwen3 EP=4), `E=8,N=3584` (Mixtral TP=4), `E=2,N=14336` (Mixtral EP=4), and the FP8 shape `E=128,N=192,...,block_shape=[64,64]`. All our BF16 numbers therefore use fallback settings. Tuning them is a standard vLLM job (`benchmarks/kernels/benchmark_moe.py --tune`); the resulting files can be contributed upstream.

**First test: borrow the H200's settings.** The H200 uses the same Hopper chip as the GH200 (its memory differs), and vLLM ships H200 files for the two TP=4 shapes. We copied them under the GH200's device name (`results/moe_configs/h200/`, lever `moecfgh200`, which points `VLLM_TUNED_CONFIG_FOLDER` at the folder; the sweep checks the server log says `Using configuration from` it). Jobs 4143611 (Qwen3) and 4143612 (Mixtral), 3 repeats, same node and job as the reference:

![Qwen3: H200 MoE kernel settings](img/serve_moecfg.svg)

![Mixtral: H200 MoE kernel settings](img/serve_moecfg_mixtral.svg)

| Model | Setting | 256 requests at once | 512 requests at once | Median time per token at 512 |
|---|---|---|---|---|
| Qwen3-30B-A3B | fallback settings | 3,885 | 4,363 | 24.7 ms |
| Qwen3-30B-A3B | H200 settings | 3,545 (−9%) | 4,384 (+0%) | 23.3 ms |
| Qwen3-30B-A3B | H200 settings + FP8 KV cache | 3,628 (−7%) | 4,221 (−3%) | 23.3 ms |
| Mixtral-8x7B | fallback settings | 2,365 | 2,798 | 42.5 ms |
| Mixtral-8x7B | H200 settings | 2,387 (+1%) | 2,928 (+5%) | 39.4 ms |
| Mixtral-8x7B | H200 settings + FP8 KV cache | 2,445 (+3%) | 3,013 (+8%) | 39.1 ms |

- **Mixtral gains 5% at 512 requests at once and its time per token falls 7%.** With the FP8 KV cache it reaches 3,013 tokens/s per GPU, its best at the time (the FP8 KV cache alone gave 2,843 at 512 in job 4108485, a different node).
- **Qwen3 gains nothing, and its repeats scatter**: 3,350 to 3,831 at 256 with the H200 settings against 3,863 to 3,928 with the fallback. No repeat was preempted and GPU power and use are the same. Qwen3's experts are small (192 columns per GPU under TP=4), so the kernel is short; likely it is more sensitive to block sizes chosen for another machine's timing (not checked).
- So the settings matter, and the H200's are right for Mixtral's large experts and wrong for Qwen3's small ones.
- Generated text is the same as with the fallback settings.

**Second test: tune on the GH200.** `bench/serve/tune_moe.py` times every setting in vLLM's search space (1,920 block sizes, warp and stage counts, of which 616 do not fit in shared memory) at 18 batch sizes with vLLM's own `benchmark_config`, the same measurement as vLLM's `benchmark_moe.py --tune`. It splits the settings over the 4 GPUs and saves after each one, so preempted jobs resume (job 4151946 and its resubmits, raw timings in `results/moe_tune/`). It took about 30 minutes per shape. The fastest setting per batch size went to `results/moe_configs/gh200/` (lever `moecfggh200`); the last shape (Mixtral EP) was not finished. Jobs 4171837 and 4171841, 3 repeats, all settings in the same job:

![Qwen3: GH200-tuned MoE kernel settings](img/serve_tuned.svg)

![Mixtral: GH200-tuned MoE kernel settings](img/serve_tuned_mixtral.svg)

| Setting | Qwen3, 256 at once | Qwen3, 512 | Mixtral, 256 | Mixtral, 512 |
|---|---|---|---|---|
| fallback settings (TP) | 3,929 | 4,311 | 2,358 | 2,821 |
| H200 settings | 3,842 (−2%) | 4,051 (−6%) | 2,500 (+6%) | 2,988 (+6%) |
| GH200-tuned settings | 3,401 (−13%) | 4,118 (−4%) | 2,117 (−10%) | 2,959 (+5%) |
| EP, fallback | 3,637 (−7%) | 4,273 (−1%) | 1,986 (−16%) | 2,337 (−17%) |
| EP, GH200-tuned | 3,366 (−14%) | 4,136 (−4%) | – | – |

- **Our tuned settings make serving slower**, by 4–14% except Mixtral at 512. The H200 settings again gain Mixtral 6% at both loads, the same as in job 4143612.
- **In the kernel timings the tuned settings beat the H200's by only 0–2%** (e.g. Mixtral TP at batch 256: 265 µs against 267 µs). That is within the spread between the four GPUs, and our split confounds the two: settings are assigned to GPUs in the search order, whose last parameter is `num_stages`, so each GPU timed exactly one stage count (GPU 1 all of `num_stages=3`, which won most batch sizes). A fair ranking would time the leading candidates again on one GPU.
- **The bigger problem is that the kernel benchmark does not predict serving.** It times the MoE layer alone, with random weights, uniform routing and the data warm in cache, then picks among settings within 2% of each other; in the server the same choice moves throughput by 10%. Repeats with tuned settings also scatter more (Qwen3 3,065 to 3,780 at 256), as with the H200 settings on Qwen3 before.
- So we do not contribute the tuned files to vLLM. The H200 settings for Mixtral's TP shape are the one kernel-settings change that helps; vLLM could fall back to H200 files on the GH200, which has the same Hopper chip.

## 8. Chunked prefill

vLLM reads new prompts in chunks, at most a fixed number of prompt tokens per step, so that requests already generating are not stalled. The default budget in our setup is 8,192 tokens. Same jobs and references as in [Precision](#3-precision-kv-cache-and-weights); the bars are in the charts there.

Qwen3-30B-A3B:

| Budget | 32 at once | 256 at once | Time to first token, p99 | Median time per token | Longest gap between tokens, p99 |
|---|---|---|---|---|---|
| 2,048 | 1,023 (−13%) | 2,446 (−37%) | 8.0 s | 23 ms | 61 ms |
| 8,192 (default) | 1,170 | 3,894 | 2.6 s | 15 ms | 75 ms |
| 32,768 | 1,063 (−9%) | 3,930 (+1%) | 2.4 s | 14 ms | 52 ms |

Latency columns are at 256 requests at once.

- **A smaller budget is clearly worse**: prompts queue for their turn, so the wait for the first token triples and throughput falls by 37%.
- **A larger budget changes little**: same throughput at 256 requests at once and shorter gaps between tokens, but the median wait for the first token doubles (from about 0.45 s to 1.2 s).
- The 32-requests point for 32,768 is noisy: the two repeats gave 973 and 1,152.
- The default is a sensible setting for 1,024-token prompts.

Mixtral-8x7B:

| Budget | 32 at once | 256 at once | Time to first token, p99 | Median time per token | Longest gap between tokens, p99 |
|---|---|---|---|---|---|
| 2,048 | 661 (−9%) | 2,224 (−5%) | 7.0 s | 26 ms | 55 ms |
| 8,192 (default) | 726 | 2,352 | 5.6 s | 26 ms | 168 ms |
| 32,768 | 662 (−9%) | 2,362 (+0%) | 5.4 s | 22 ms | 62 ms |

- **Same conclusion as for Qwen3: the default is right.** A smaller budget loses 5% at 256 requests at once (37% on Qwen3); a larger one changes nothing there.
- The larger budget costs 9% at 32 requests at once in both repeats (664 and 659), and the median wait for the first token at 256 rises from 0.7 s to 2.5 s.
- Both non-default budgets cut the longest gaps between tokens from 168 ms to about 60 ms.
- The 32-requests point for 2,048 is noisy: the two repeats gave 600 and 722.

## 9. Larger models

### gpt-oss-120b

`openai/gpt-oss-120b` has about 117 billion parameters, four times Qwen3, and ships with 4-bit (MXFP4) weights. Like Qwen3 it is fine-grained: 128 experts, 4 active per token. It loads with TP=4, so it does not hit the slicing problem of Qwen3's quantised checkpoints. Real-text prompts, no failed requests. Settings were measured twice: job 4107379 (2 repeats, at 32 and 256 requests at once) and job 4113254 (3 repeats, at 256 and 512); batching in job 4108483.

![Tokens/s per GPU for gpt-oss-120b without optimisations and with CUDA graphs](img/serve_gptoss.svg)

Job 4113254, 3 repeats:

| Setting | 256 at once | 512 at once | vs CUDA graphs at 256 | at 512 | Repeats at 256 |
|---|---|---|---|---|---|
| Unoptimised | 1,044 | 1,784 | – | – | 1,019 to 1,084 |
| CUDA graphs | 3,019 | 3,490 | – | – | 2,962 to 3,098 |
| CUDA graphs + EP | 2,813 | 3,364 | −7% | −4% | 2,647 to 2,986 |
| CUDA graphs + FP8 KV cache | 2,927 | 3,307 | −3% | −5% | 2,640 to 3,072 |

![Change in tokens/s per GPU for EP and the FP8 KV cache, gpt-oss-120b](img/serve_gptoss_levers.svg)

Batching, TP=4 with CUDA graphs (also in the chart in [Load](#2-load-how-many-requests-at-once)):

| Requests at once | Tokens/s per GPU | Median time per token | Time to first token, p99 |
|---|---|---|---|
| 32 | 591 | 7 ms | 6.6 s |
| 64 | 948 | 13 ms | 3.9 s |
| 128 | 1,659 | 16 ms | 3.5 s |
| 256 | 2,570 | 21 ms | 4.6 s |
| 512 | 3,652 | 32 ms | 6.2 s |
| 1,024 | 3,752 | 56 ms | 13.6 s |

- **Peak: 3,752 tokens/s per GPU at 1,024 requests at once**, 84% of Qwen3-30B-A3B's best with TP (4,484) with a model four times the size, and above Mixtral's best (3,105).
- **Throughput follows the parameters used per token, not the model size.** Per token, Qwen3 uses about 3 billion parameters, gpt-oss-120b about 5 billion and Mixtral about 13 billion; their best numbers are 5,133, 3,752 and 3,105.
- **CUDA graphs give 2.9× at 256 requests at once and 2.0× at 512**, close to Qwen3's 3.4× at 256 and above Mixtral's 1.5×.
- **gpt-oss-120b keeps gaining up to 512 requests at once** (+42% over 256, against +10% for Qwen3 and +18% for Mixtral), then levels off (+3% at 1,024).
- **EP and the FP8 KV cache do not help.** With 3 repeats both are slower at both loads (−3% to −7%), as in the first job (−13% and −5%). The size of the loss is not firm: single repeats overlap with the reference.
- **This model varies between jobs.** CUDA graphs at 256 gave 2,656 and 2,570 in the first two jobs and 3,019 here. Comparisons inside one job hold; numbers from different jobs differ by up to 15%.
- **The numbers at 32 requests at once are not usable.** The same setting gave 803 and 1,152 in one job and 573 and 609 in the other.

### Qwen3-235B-A22B (FP8)

`Qwen/Qwen3-235B-A22B-FP8` (239 GB, 128 experts of width 1,536, 8 active per token, 22 billion active parameters) is the largest model we serve and the same fine-grained family as Qwen3-30B-A3B. Under TP=4 its expert slices are 384 wide, a multiple of the 128-wide FP8 blocks, so stock vLLM loads it (Qwen3-30B-A3B's FP8 checkpoint does not, see [Precision](#3-precision-kv-cache-and-weights)). The checkpoint is downloaded to scratch in a job first (`bench/serve/download.sbatch`, 86 s). The first server start took 8 minutes.

Job 4171842, all settings in one job, 2 repeats (the first attempt, job 4156073, ran only vLLM's defaults: 409, 1,110 and 1,134, within 2% of the numbers below):

![Qwen3-235B: unoptimised, defaults and FP8 KV cache](img/serve_235b_ladder.svg)

![Qwen3-235B: levers](img/serve_235b.svg)

| Setting | 32 at once | 256 at once | 512 at once | Median time per token at 512 |
|---|---|---|---|---|
| Unoptimised (eager) | 70 | 506 | 642 | 140.1 ms |
| vLLM defaults (CUDA graphs) | 405 | 1,099 | 1,122 | 89.4 ms |
| FP8 KV cache | 401 | 1,118 (+2%) | 1,389 (+24%) | 87.0 ms |
| FP8 KV cache + H200 kernel settings | 371 | 1,118 (+2%) | 1,392 (+24%) | 86.8 ms |
| DP attention + FP8 KV cache (job 4173483, against TP + FP8 KV cache there) | – | 1,204 (+7%) | **1,474 (+4%)** | 77.0 ms |
| EP | 374 (−8%) | 1,074 (−2%) | 1,120 (−0%) | 89.3 ms |

- **The FP8 KV cache is worth 24% at 512 requests at once**, far more than on the smaller models (+4% for Qwen3-30B-A3B). The weights leave 28 GiB per GPU for the cache, room for 377 requests of 1,664 tokens; with vLLM's defaults throughput stops growing above 256 and the rest wait (median first-token wait 7 s). FP8 halves each request's cache, so all 512 run at once.
- **CUDA graphs are worth 5.8× at 32, 2.2× at 256 and 1.7× at 512 requests at once** over the eager server, which spends 107–141 ms per token. With the FP8 KV cache alone the server is 2.2× the unoptimised one at 512 (1,389 against 642), the same ratio as Qwen3-30B-A3B's (2.2×).
- **DP attention adds 4–7% on top of the FP8 KV cache** (job 4173483, 2 repeats, against TP + FP8 KV cache in the same job: 1,122 and 1,411 at 256 and 512). Each GPU holds a quarter of every expert and its own copy of the attention weights, and the 239 GB still fit. The best setting is 2.3× the unoptimised server at 512 requests at once.
- **EP costs little here** (−2% at 256, −0% at 512, −8% at 32), much less than for Qwen3-30B-A3B (−7%). Each GPU holds 32 whole experts of width 1,536, so the expert GEMMs stay large.
- vLLM runs the MoE layers with its Triton FP8 kernel, again without GH200 settings (`E=128,N=384,...,fp8_w8a8,block_shape=[128,128]`). vLLM's H200 settings for that shape change nothing (+0.2%).
- Each server start reads 239 GB from scratch: 8 minutes for the first, and several preemptions each cost a restart.

## 10. Granularity sweep with the training models

Qwen3-30B-A3B and Mixtral-8x7B differ in much more than expert size (layers, hidden size, work per token), so they cannot answer the research question alone. Here we serve the training sweep's models (`bench/train/models.sh`): hidden size 2,048, 16 layers, 16 heads, 8g experts of width 8,192/g, g of them per token. Every model does the same expert work per token and holds the same expert parameters; only the granularity changes. vLLM loads them with random weights (`--load-format dummy`, configs from `bench/serve/gmodel.py`) and uniform routing, like training's forced load balancing; this is a measurement of speed, so no trained weights are needed. Random-token prompts, 1,024 in, 512 out, 3 repeats.

Settings per model: one GPU alone, without any communication (lever `gpu1`, a quarter of the requests, so the load per GPU is the same); TP=4; DP attention with sliced experts; DP attention + EP on 1 node; DP attention + EP on 2 nodes. 64 and 128 requests per GPU.

**Prediction, written down on 13 Dec 2026 before the sweep ran:** with vLLM's exchange every token goes to every GPU, so the extra time per step on 2 nodes depends on the layers and the requests per engine, not on g: **about 8.4 ms at 128 requests per engine, for every model g1 to g16** (7.6 ms at 64). A sparse exchange, as in Megatron or DeepEP, would grow with the experts per token: 6.9 ms for g1 to 9.3 ms for g16. On one node, the 1-GPU control shows how much the kernels alone lose as experts get smaller.

![Granularity sweep: measured against predicted](img/serve_granularity.svg)

| Model | Experts × width, per token | 1 GPU | TP=4 | DP attention, sliced | DP attention + EP, 1 node | DP attention + EP, 2 nodes | Extra ms per step on 2 nodes (predicted 8.4) |
|---|---|---|---|---|---|---|---|
| g1 | 8 × 8,192, 1 | 8,824 | 5,084 | 8,705 | 8,113 | 4,837 | 7.5 |
| g2 | 16 × 4,096, 2 | 9,101 | 4,896 | 8,792 | 8,368 | 4,628 | 8.2 |
| g4 | 32 × 2,048, 4 | 8,913 | 4,945 | 8,694 | 8,436 | 4,837 | 7.2 |
| g8 | 64 × 1,024, 8 | 9,029 | 4,609 | 8,446 | 8,194 | 4,992 | 7.5 |
| g16 | 128 × 512, 16 | 8,826 | 5,417 | 8,403 | 8,342 | 4,936 | 8.3 |

Tokens/s per GPU at 128 requests per GPU, means of 3 repeats, 6 where g1, g2 and g16 were measured again on other nodes (repeats within 6% of each other, except TP=4, up to 14%, and g1 on 2 nodes, 11%). Extra time per step = median time per token on 2 nodes at 1,024 requests at once minus 1 node at 512. At 64 requests per GPU it is 8.1, 8.2, 7.1, 7.1 and 7.9 ms (predicted 7.6). Jobs: 1 node 4174771, 4174772, 4173529, 4173530, 4173532, repeats 4176535–4176537 (the 1-GPU points of g1 and g2 also from 4173527 and 4173528, which were preempted); 2 nodes 4174775, 4173534–4173537, repeats 4176540 and 4176541. The g1 2-node points, measured twice on different nodes (4173533, preempted, and 4174775), agree within 1%.

**What it shows**

- **The two-node cost does not follow granularity.** Two nodes add 7.2–8.3 ms per step for every model g1 to g16. Measured again on other nodes, g2 and g16 give 8.0 and 8.5 ms against 8.5 and 8.0 the first time, so differences of half a millisecond between models are node-to-node noise. The prediction made before the run, 8.4 ms for every g, is within 14% at every point. A sparse exchange would rise from 6.9 to 9.3 ms; the measurement does not (g1 to g16: +0.8 ms at 128 requests per GPU, −0.2 ms at 64). At 128 requests per GPU both models miss by about as much (root-mean-square 0.8 ms each); at 64 the flat one fits better (0.5 against 0.8 ms). The model was fitted on two real models with 32 and 48 layers and predicted a 16-layer shape it had never seen. Most of the cost is latency: 2 exchanges per layer × 16 layers × 0.21 ms = 6.8 ms of the 7.2–8.3.
- **Within one node, EP penalises coarse experts, and the penalty follows the load imbalance.** EP against DP attention with sliced experts, at 128 and 64 requests per GPU: g1 −7% and −10%, g2 −5% and −6%, g4 −3% and −5%, g8 −3% and −3%, g16 −1% and −1% (128 per GPU pooled over both runs). With EP each GPU holds whole experts, so the busiest GPU sets the step time. With uniform routing that GPU gets 9.5, 6.3, 4.4, 3.0 and 2.2% more expert work than the mean at 128 requests per GPU (13.1 to 3.0% at 64; simulated in `theory/serve_comm.py`). Fewer, larger experts mean fewer token-expert pairs to average over. The measured penalty is about three quarters of the simulated imbalance at every point, which fits a step that is mostly, but not only, expert work. This is the same direction as the real models (Mixtral −17% with EP, Qwen3 −1 to −7%, section 5). This explanation came after the measurement, unlike the network prediction.
- **Granularity barely costs the kernels.** Alone on one GPU, g1 to g16 stay within 8,824–9,101 tokens/s per GPU at 128 requests per GPU (±3%, the noise). The expert GEMMs are small and memory-bound for every g, so slicing them finer changes little. Only at low load does it show: at 32 requests per GPU g16 is 3.5% slower than g1 (4,427 against 4,588, repeats within 1.5%), at 256 the three measured models are within ±1%.
- **For a model this small, every GPU-to-GPU exchange is the cost.** TP=4 runs at 51–61% of the speed of one GPU alone, because it exchanges after every layer for little work. One engine per GPU (DP attention) gets back to within 1–9% of the single GPU, with or without EP. Going to two nodes costs 39–45% of that, for every g, and four nodes 70–72%.
- **For serving, the answer to the research question is "not on two nodes, and only a little on four".** vLLM sends every token to every GPU whatever the granularity, so the network cost is set by the number of exchanges (layers), their latency and the number of GPUs, not by g. On 4 nodes g16 costs 1.5–4.8 ms more per step than g4 (below, confirmed by a repeat), the first sign of granularity in the network cost, but the node count costs far more: 7 ms per step on 2 nodes, 18–24 on 4. Finer experts help EP inside a node, by balancing the load. A sparse exchange would make the network cost grow with g, which is the regime training is in.

**Prediction for 4 nodes, written down on 13 Dec 2026 before the run** (g1, g4 and g16, DP attention + EP over 16 GPUs, against 1 node at the same requests per GPU): with vLLM's exchange a GPU moves 3× the bytes it moves on 2 nodes (it receives every token from 12 GPUs on other nodes instead of 4), while the latency term stays at 6.8 ms. That gives **14.8 ms extra per step at 128 requests per GPU (10.8 at 64), the same for every g**, if the bandwidth per GPU falls to 25 GB/s on 4 nodes, or 11.8 ms (9.3) if it stays at the 40 GB/s measured on 2 nodes. A 4-node all-to-all in the same night measures which. A sparse exchange would give 7.2 ms (g1) to 12.8 ms (g16). If the cost is flat in g again and lands in the vLLM range, the model holds out of sample twice; if it grows with g, the model misses something.

| Model | DP attention + EP, 4 nodes, tokens/s per GPU | Extra ms per step on 4 nodes, 128 per GPU (first, repeat) | At 64 per GPU (first, repeat) | Jobs |
|---|---|---|---|---|
| g1 | 2,388 | 19.9* | 19.3* | 4176522 |
| g4 | 2,434 | 19.3 (19.3, 19.3) | 18.0 (17.6, 18.4) | 4176523, 4179962 |
| g16 | 2,339 | 24.1 (24.4, 23.9) | 19.5 (19.4, 19.6) | 4176524, 4179963 |

\* g1 has 8 experts for 16 GPUs: vLLM places one on each GPU of the first two nodes and none on the other two (`Local/global number of experts: 0/8` in their logs), so it is not comparable. The 4-node all-to-all measured 25.0 GB/s per GPU at 256 MB (job 4176520), so the 25 GB/s case applies: 14.8 ms predicted at 128 requests per GPU, 10.8 at 64.

- **The prediction missed: 4 nodes cost 30–80% more than predicted** (18.0–24.1 ms against 10.8–14.8). The bandwidth was right, so the bytes explain 4.0 ms (64 per GPU) and 8.1 ms (128); the remaining 11–16 ms is latency, 0.35–0.50 ms per exchange, about twice the 0.21 ms fitted on 2 nodes. The model assumed the latency per exchange is fixed; it grows with the GPUs taking part. A ring all-gather over 16 GPUs takes 15 steps against 7 over 8 (×2.1), which fits, but this explanation came after the measurement.
- **On 4 nodes granularity starts to show.** g16 costs 1.5 ms more per step than g4 at 64 requests per GPU and 4.8 ms more at 128; a sparse exchange would predict 2.3 and 4.5 ms more. Load imbalance cannot explain it, since g4 has fewer experts per GPU and would be the more imbalanced one. **The repeat confirms the gap**: 4.6 ms at 128 (5.1 in the first job) and 1.2 ms at 64 (1.8); each model's time per token agrees within 0.8 ms between the two jobs, while throughput varies by up to 8% (g4 at 128: 2,532 and 2,337).
- **Four nodes keep 28–30% of one node's throughput per GPU** (2,339–2,434 against 8,113–8,436 tokens/s per GPU, means over both jobs).

![Extra time per decode step against node count: measured, predicted before the run, and with the latency growing with the GPUs](img/serve_scaling.svg)

**Prediction for the EP load imbalance, written down on 13 Dec 2026 before the run.** The imbalance explanation above was fitted after the fact, so we test it at loads it has not seen: g1, g2 and g16 on 1 node at 32 and 256 requests per GPU. The simulated extra load on the busiest GPU is 18.5, 12.6 and 4.4% at 32 per GPU and 6.7, 4.4 and 1.6% at 256. With the same factor of three quarters, EP should lose against sliced experts **about 14, 9 and 3% at 32 per GPU, and 5, 3 and 1% at 256**: larger for coarser experts at every load, and smaller as the load grows. The same jobs repeat the 128-per-GPU points, and g2 and g16 are measured again on 2 nodes, to see how much of the spread in the extra time per step (7.2–8.5 ms) is node-to-node noise.

| Model | EP against sliced, 32 per GPU (predicted) | 128 per GPU, repeat (first run) | 256 per GPU (predicted) | 1 GPU at 32 and 256 per GPU | Extra ms on 2 nodes, repeat (first run) | Job |
|---|---|---|---|---|---|---|
| g1 | −14.7% (−14%) | −6.6% (−7%) | −7.6% (−5%) | 4,588 and 10,948 | – (7.3) | 4176535 |
| g2 | −5.3% (−9%) | −5.8% (−4%) | −6.9% (−3%) | 4,526 and 11,035 | 8.0 (8.5) | 4176536, 4176540 |
| g16 | −3.6% (−3%) | −2.4% (+1%) | +5.2% (−1%) | 4,427 and 10,811 | 8.5 (8.0) | 4176537, 4176541 |

- **Partly confirmed.** At 32 requests per GPU g1 and g16 land on the prediction (−14.7 and −3.6% against −14 and −3%); g2 loses less than predicted (−5.3 against −9%). Coarser experts lose more at 32 and at 128 requests per GPU, in both runs, and g1's penalty halves from 32 to 128 per GPU, as the simulated imbalance does.
- **256 requests per GPU does not measure it**: the four-engine servers are past their peak there (g1 with sliced experts falls from 8,705 at 128 to 8,083 tokens/s per GPU) and repeats spread up to 25% (g16 sliced: 6,336–8,138), more than the penalties.

![EP's measured loss against the simulated load imbalance, g1 to g16 at 32, 64 and 128 requests per GPU](img/serve_imbalance.svg)

## Unoptimised and best numbers

### Final numbers

One job per model at peak load with the unoptimised server, vLLM's defaults (CUDA graphs, TP=4) and our best setting, 3 repeats each (jobs 4156079 and 4156080). Same node, so the ratios do not carry node-to-node variance.

| Model | Requests at once | Unoptimised (eager) | vLLM defaults (CUDA graphs) | Best setting | Best vs unoptimised | Best vs defaults |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | 512 | 2,371 | 4,193 | **5,133** (DP attention + FP8 KV cache) | 2.2× | +22% |
| Qwen3-30B-A3B | 1,024 | 3,541 | 3,390 | 5,006 (DP attention + FP8 KV cache) | 1.4× | +48% |
| Mixtral-8x7B | 512 | 2,521 | 2,745 | 2,855 (FP8 KV cache + H200 kernel settings + graphs to 1,024) | 1.13× | +4% |
| Mixtral-8x7B | 1,024 | 2,858 | 2,859 | **3,105** (same) | 1.09× | +9% |

- **Qwen3: 5,133 tokens/s per GPU**, 2.2× the unoptimised server and 22% above vLLM's defaults. The gain over the defaults comes from DP attention: one engine per GPU for attention, experts still sliced across the 4 GPUs. The H200 kernel settings for that shape (`E=128,N=192`, confirmed in the server log) add nothing (5,141, inside the noise).
- **Mixtral: 3,105 tokens/s per GPU** at 1,024 requests at once, 9% above the defaults. At that load the default server runs without CUDA graphs (it captures up to batch 512), so it is no faster than the eager one.
- At 1,024 requests at once TP Qwen3 is past its peak: 24 of 6,144 requests failed with "Server disconnected" at the client (8 for the unoptimised server, 16 and 30 for unoptimised Mixtral). The best settings had no failures.
- Median time per token at the headline points: Qwen3 49.5 ms unoptimised, 26.0 ms defaults, 21.8 ms best; Mixtral at 1,024: 75.6, 73.1 and 64.7 ms.

### Earlier comparison at 256 requests at once

The unoptimised server (eager, TP=4), the same server with CUDA graphs, and the combination CUDA graphs + FP8 KV cache + prefill budget 32,768, all three in one job per model (4101746 for Qwen3, 4101748 for Mixtral). Real-text prompts.

![Generated tokens/s per GPU without optimisations and with the best combination](img/serve_best.svg)

| Model | Requests at once | Unoptimised | CUDA graphs | Combination | Combination vs unoptimised | Combination vs CUDA graphs |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | 32 | 158 | 1,174 | 1,156 | 7.3× | −1% |
| Qwen3-30B-A3B | 256 | 1,160 | 3,886 | 4,030 | 3.5× | +4% |
| Mixtral-8x7B | 32 | 214 | 726 | 669 | 3.1× | −8% |
| Mixtral-8x7B | 256 | 1,561 | 2,368 | 2,446 | 1.6× | +3% |

- **At 256 requests at once the combination reaches 4,030 tokens/s per GPU for Qwen3 and 2,446 for Mixtral**, 3.5× and 1.6× the unoptimised server.
- **CUDA graphs carry almost all of it.** The other two settings together add 3–4% at 256 requests at once; at 32 they add nothing on Qwen3 and cost 8% on Mixtral.
- **The settings do not add up.** On Qwen3 the FP8 KV cache alone gave +4.5% (4,068, job 4088844) and with the larger budget +3.7%. On Mixtral it gave +2.8% alone and +3.3% combined. The differences are inside the noise.
- **The larger budget costs latency for no throughput**: the median wait for the first token at 256 rises from 0.5 s to 1.4 s on Qwen3 and from 0.8 s to 2.4 s on Mixtral. The setting we recommend is CUDA graphs + FP8 KV cache with the default budget.
- The unoptimised numbers on real text are slightly below those on random-token prompts (1,160 against 1,341 for Qwen3, 1,561 against 1,588 for Mixtral, different jobs).
- FP8 weights with the FP8 KV cache (EP) were not run.

![Unoptimised server against the best setting, both at 512 requests at once](img/serve_peak_ratio.svg)

- **At the peak load the optimisations are worth much less than at 256.** The unoptimised server also gains from the extra requests: from 1,160 to 2,410 for Qwen3 (2.1×) and from 1,561 to 2,364 for Mixtral (1.5×), while the optimised one gains 11% and 17% (4,051 to 4,484 and 2,424 to 2,843, job 4108481 and 4108485). So the gain falls from 3.5× to 1.9× for Qwen3 and from 1.6× to 1.2× for Mixtral. Unoptimised Mixtral at 512 is as fast as Mixtral with CUDA graphs at 256 (2,368). CUDA graphs remove a fixed cost per step, and with more requests per step that cost is spread over more tokens.
- The unoptimised numbers at 512 come from jobs 4113255 and 4113256 (2 repeats each: 2,390 and 2,431 for Qwen3, 2,378 and 2,349 for Mixtral); the best ones from 4108481 and 4108485 (3 repeats). Different jobs on different nodes, so a few percent either way is noise.
- In the first Mixtral repeat 14 of 1,024 requests failed with "Server disconnected" at the client; the server log shows no error. The throughput counts only completed requests, so it is about 1% low. Earlier runs at 512 and 1,024 requests at once had no failures.

## Pending results

**15 Dec update.** The workload studies and the native TP1 and TP2 FP8 controls are complete. The combined FP8 weights and FP8 KV cache experiment under EP remains open.

<details>
<summary>Original planning table from 13 December</summary>

Templates for results not yet measured; rerun `python3 bench/parse.py` and `python3 bench/plot_serve.py` when they land, then copy the numbers in.

**Workloads beyond fixed 1,024/512 requests** *(Alexandros, branch `feat/serving-workloads`)*:

| Experiment | Model | Setting | Tokens/s per GPU | Median time per token | Time to first token, p99 | Job |
|---|---|---|---|---|---|---|
| GPUs per model copy (TP=1, 2, 4) | TBD | TBD | TBD | TBD | TBD | TBD |
| Prefix caching, shared prompt prefix | TBD | TBD | TBD | TBD | TBD | TBD |
| Highest throughput at a latency target | TBD | TBD | TBD | TBD | TBD | TBD |

**Not run:** FP8 weights together with the FP8 KV cache (EP); FP8 weights at TP=2 or TP=1, where the slices stay a multiple of 128.

</details>

## Workload results (Alexandros)

The table completes the original workload plan. Rates are generated tokens per second per active GPU. Median time per output token (TPOT) and p99 time to first token (TTFT) are means of the two run-level percentiles. The [scaling study](#gpus-per-model-copy-alexandros) explains the missing Mixtral TP1 point.

| Experiment | Model | Setting | Tokens/s/GPU | Median TPOT (ms) | p99 TTFT (ms) | Source |
|---|---|---|---:|---:|---:|---|
| GPUs per copy | Qwen3 | TP1 / TP2 / TP4 | 5,511 / 5,216 / 3,903 | 34.0 / 23.0 / 14.8 | 10,775 / 4,155 / 2,771 | [Scaling](../results/tp-4106640-a0.csv) |
| GPUs per copy | Mixtral | TP2 / TP4 | 2,625 / 2,332 | 44.9 / 24.9 | 11,167 / 5,654 | [Scaling](../results/tp-4106640-a0.csv) |
| Shared prefix | Qwen3 | Cache on | 5,050.5 | 11.3 | 1,142 | [4091735](../results/prefix-4091735.csv) |
| Shared prefix | Mixtral | Cache on | 3,300 | 17.0 | 2,064 | [4091842](../results/prefix-4091842.csv) |
| Latency target | Qwen3 | 24 requests/s offered | 2,881 | 30.0 | 299 | [4097323](../results/latency-4097323-a0.csv) |
| Latency target | Mixtral | 16 requests/s offered | 1,950 | 22.2 | 185 | [4105014](../results/latency-4105014-a0.csv) |

The [speculative decoding runs](#speculative-decoding-alexandros) vary concurrency and draft length. The [Qwen3 follow-ups](#follow-up-experiments-on-qwen3-alexandros) compare routing, prompt lengths and FP8 weights under different loads. Each study uses its own matched control.

## Prefix caching (Alexandros)

We tested whether reusing the start of a prompt saves enough work to change serving throughput. Each request had 1,024 input tokens and generated 512 tokens. In one workload, every prompt shared its first 768 tokens. In the control, each prompt started with a different passage, but the final 256 tokens matched the corresponding shared-prefix prompt.

Each repeat started with a fresh server. We warmed it up with 256 requests from the same workload, then measured 512 more at a concurrency of 256. On the shared workload, that gave the server a chance to cache the common passage before measurement. We used the same prompts with caching off and on. The figure shows the mean of two full runs per setting.

![Throughput and p99 time to first token with caching off and on for distinct and shared prefixes](img/workload_prefix.svg)

With a shared prefix, caching raised throughput from 3,928 to 5,050 generated tokens/s/GPU on Qwen3 (+29%) and from 2,380 to 3,300 on Mixtral (+39%). The slowest requests also started generating sooner. The p99 time to first token fell from 2.77 to 1.14 seconds on Qwen3 and from 5.65 to 2.06 seconds on Mixtral. The median first-token wait actually rose on both models, so the latency improvement was at the tail. With distinct prefixes the throughput changes were small, +0.4% and +2.0%. [Qwen3 measurements](../results/prefix-4091735.csv) · [Mixtral measurements](../results/prefix-4091842.csv)

### What changed for a typical request?

We cut passages from *War and Peace* with each model’s tokenizer. The [prompt generator](../bench/serve/prefix/run.py) checks that decoding and re-encoding each passage preserves the token IDs. It rejects duplicate starting blocks in the control and duplicate suffix starts in the shared workload. Each run uses disjoint warmup and measurement requests. This isolates reuse of the first 75% of the prompt.

Each cell shows caching off → on. We averaged the two per-run percentiles. Time to first token (TTFT) measures startup, time per output token (TPOT) averages the gaps within each response, and inter-token latency (ITL) measures individual gaps.

| Model | Prefix | Tokens/s/GPU | Median TTFT (ms) | p99 TTFT (ms) | Median TPOT (ms) | p99 ITL (ms) |
|---|---|---:|---:|---:|---:|---:|
| Qwen3 | distinct | 3,903.0 → 3,918.0 | 608 → 452 | 2,771 → 2,802 | 14.8 → 15.0 | 74.6 → 74.8 |
| Qwen3 | shared | 3,927.5 → 5,050.5 | 525 → 689 | 2,774 → 1,142 | 14.8 → 11.3 | 74.4 → 27.8 |
| Mixtral | distinct | 2,332.0 → 2,379.0 | 826 → 745 | 5,654 → 5,602 | 24.9 → 25.0 | 165.0 → 165.3 |
| Mixtral | shared | 2,380.5 → 3,300.0 | 747 → 1,293 | 5,648 → 2,064 | 24.9 → 17.0 | 165.4 → 25.1 |

The largest change in streaming smoothness was on Mixtral. With a shared prefix, its p99 token gap fell by 85% while the median first-token wait rose by 0.55 seconds. A user near the middle of the distribution waited longer to start, then saw fewer long pauses. The distinct-prefix control showed almost no change in p99 ITL. These results apply to one warm, shared cache. The test does not establish how often requests would hit a cache when several replicas serve different prefixes.

## Throughput at a latency target (Alexandros)

How much traffic could one four-GPU copy sustain while keeping the p99 wait for the first token at or below one second and p99 time per output token at or below 50 ms? We sent 2,048 requests per run at each of six arrival rates, sweeping up in the first repeat and down in the second. A rate passed if both repeats met both latency targets, completed every request and achieved at least 90% of the offered rate.

![Measured throughput, p99 first-token wait and p99 time per output token across six offered request rates; dashed lines mark the latency limits](img/workload_latency.svg)

| Model | Highest passing offered rate | Achieved requests/s | Generated tokens/s/GPU | p99 first token | p99 per output token |
|---|---:|---:|---:|---:|---:|
| Qwen3 | 24 | 22.51 | 2,881 | 299 ms | 32.7 ms |
| Mixtral | 16 | 15.24 | 1,950 | 185 ms | 25.2 ms |

The table averages the two repeats at the highest passing rate for each model. Offered rate is how quickly the client sends requests. Achieved rate counts completions over the full run, including the time it takes to finish the last requests.

At 32 offered requests/s, Qwen3 completed about 24 requests/s. Its p99 first-token wait rose to 1.63–1.77 seconds, and its p99 time per output token reached about 65 ms. Mixtral still met the first-token target at 24 requests/s, but its p99 time per output token reached 66–71 ms. Both models also fell below 90% of the offered rate at those points. The sweep tells us which tested rates worked. The exact cutoff between adjacent rates is still open. [Qwen3 sweep](../results/latency-4097323-a0.csv) · [Mixtral sweep](../results/latency-4105014-a0.csv)

### Where the latency targets fail

We disabled prefix caching, used distinct prompts, and warmed up each repeat with 32 requests. The [load generator](../bench/serve/latency/run.py) sent requests at a specified rate without limiting the number in flight. This lets the queue grow if completions fall behind arrivals. Each model served 24,576 measured requests across the two passes.

Each row shows the mean of two runs. We applied the [pass criteria](../bench/serve/latency/report.py) to each run separately. The final column lists every criterion missed in either repeat.

| Model | Offered /s | Completed /s | Tokens/s/GPU | p99 TTFT (ms) | p99 TPOT (ms) | p99 ITL (ms) | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen3 | 4 | 3.98 | 509.0 | 120 | 8.6 | 50.0 | Pass |
| Qwen3 | 8 | 7.90 | 1,011.0 | 162 | 13.0 | 53.9 | Pass |
| Qwen3 | 16 | 15.49 | 1,982.0 | 178 | 22.6 | 57.2 | Pass |
| Qwen3 | 24 | 22.51 | 2,881.0 | 299 | 32.7 | 65.3 | Pass |
| Qwen3 | 32 | 24.29 | 3,109.5 | 1,704 | 65.2 | 110.0 | TTFT, TPOT, rate |
| Qwen3 | 40 | 25.38 | 3,249.5 | 8,990 | 67.1 | 117.9 | TTFT, TPOT, rate |
| Mixtral | 4 | 3.97 | 507.5 | 87 | 11.2 | 29.4 | Pass |
| Mixtral | 8 | 7.85 | 1,004.5 | 115 | 14.1 | 33.9 | Pass |
| Mixtral | 16 | 15.24 | 1,950.0 | 185 | 25.2 | 67.3 | Pass |
| Mixtral | 24 | 20.59 | 2,635.5 | 498 | 68.9 | 169.5 | TPOT, rate |
| Mixtral | 32 | 22.17 | 2,836.5 | 11,442 | 84.0 | 186.0 | TTFT, TPOT, rate |
| Mixtral | 40 | 22.24 | 2,847.5 | 19,131 | 86.3 | 187.2 | TTFT, TPOT, rate |

Raising Qwen3’s offered rate from 24 to 32 requests/s bought 8% more generated tokens/s/GPU but multiplied the p99 startup wait by 5.7. Increasing Mixtral from 32 to 40 requests/s added less than 1% throughput while its p99 startup wait grew from 11.4 to 19.1 seconds.

**Passing the TPOT target still allows occasional pauses.** At the highest passing rates, the p99 individual token gap exceeded 65 ms on both models. The 50 ms limit applies to each response’s average token gap. A service with a strict limit on individual pauses would need a separate ITL criterion.

## GPUs per model copy (Alexandros)

We split one model copy across one, two or four GPUs using tensor parallelism (TP). Each copy served 256 concurrent requests with distinct prefixes and caching off. We averaged two repeats per configuration. For TP4 we reused the matching cache-off runs from the prefix experiment.

![Throughput per model copy rises with GPU count, while throughput per active GPU falls for both models](img/workload_tp.svg)

Qwen3 served 5,511, 10,432 and 15,611 generated tokens/s per copy at TP1, TP2 and TP4. Going from one GPU to two nearly doubled throughput (+89%). Going from two to four added another 50%, so four GPUs gave one copy 2.83 times the throughput of one GPU. Throughput per active GPU fell from 5,511 to 3,903. These figures describe a single busy copy. A deployment that splits requests across several independent copies would need a separate measurement. Mixtral showed the same trade-off from two to four GPUs. Throughput per copy rose from 5,250 to 9,330 (+78%), while throughput per GPU fell from 2,625 to 2,332.

Mixtral has no TP1 point. The first job was preempted during startup. On retry the weights loaded, but vLLM reported a KV-cache budget of −2.32 GiB and could not allocate cache blocks. This is a memory limit for the tested configuration. [Per-repeat measurements](../results/tp-4106640-a0.csv) · [TP1 retry and server log](../results/tp-scaling.md)

### How much throughput does each extra GPU buy?

The [scaling benchmark](../bench/serve/tp/report.py) uses the unrounded output rate from each client log. Efficiency divides throughput per GPU by that model’s throughput per GPU at its smallest working configuration. Qwen3 therefore uses TP1 as its reference and Mixtral uses TP2.

| Model | GPUs | Tokens/s/copy | Tokens/s/GPU | Efficiency | p99 TTFT (s) | p99 TPOT (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 | 1 | 5,511 | 5,511 | 100.0% | 10.78 | 57.6 |
| Qwen3 | 2 | 10,432 | 5,216 | 94.6% | 4.15 | 23.5 |
| Qwen3 | 4 | 15,611 | 3,903 | 70.8% | 2.77 | 15.4 |
| Mixtral | 2 | 5,250 | 2,625 | 100.0% | 11.17 | 46.5 |
| Mixtral | 4 | 9,330 | 2,332 | 88.9% | 5.65 | 27.0 |

For Qwen3 the second GPU added 4,921 tokens/s. The third and fourth together added 5,178 tokens/s, or about 2,589 each. TP2 retained about 95% of the single-GPU efficiency and cut p99 time per output token from 57.6 to 23.5 ms. TP4 cut it further to 15.4 ms. The fixed concurrency puts more work on each GPU in smaller copies, so these measurements alone cannot isolate the cost of communication.

The [four-engine comparison](#four-engines-with-an-all-to-all-dp--ep) holds the GPU count fixed instead. Four busy TP1 copies cannot each receive 256 requests when the whole node has only 256 outstanding. This explains why multiplying the isolated TP1 result by four would overstate throughput at that load.

## Speculative decoding (Alexandros)

We compared the usual four-GPU CUDA graphs setup with EAGLE-3, which proposes up to five output tokens for the model to verify together. We used a draft head for each model and tested five concurrency levels. The first figure shows the original two-repeat sweep, including successful retries at 512 concurrent requests.

![Baseline and EAGLE-3 throughput at five concurrency levels for Qwen3 and gpt-oss](img/workload_spec.svg)

On Qwen3, EAGLE-3 raised throughput by 27% at 8 concurrent requests and 8% at 32. At 128, 256 and 512 it reduced throughput by 56%, 46% and 19%. On gpt-oss the baseline also had higher throughput at all three higher loads. The 512-request gpt-oss EAGLE-3 retries used a lower GPU memory utilization setting (0.82), so that point includes a configuration change. [Sweep results and retry settings](../results/spec-final.csv)

### Throughput, decode latency and draft acceptance

We used the released RedHatAI EAGLE-3 heads for Qwen3-30B-A3B and gpt-oss-120b. Both configurations used TP4, greedy sampling, CUDA graphs and a 512-sequence limit with prefix caching disabled. At each concurrency C, the [original sweep](../bench/serve/sweep.sh) warmed the first repeat with C requests, then measured 2C requests per repeat. Both methods used the same seeds.

The arrows compare ordinary decoding → EAGLE-3. Acceptance is the mean percentage of proposed draft tokens accepted, taken from the two valid client logs for each point.

| Model | Concurrent requests | Tokens/s/GPU | Change | Median TPOT (ms) | Draft acceptance |
|---|---:|---:|---:|---:|---:|
| Qwen3 | 8 | 407 → 519 | +27.4% | 4.71 → 3.05 | 30.1% |
| Qwen3 | 32 | 1,176 → 1,271 | +8.1% | 6.38 → 4.81 | 32.2% |
| Qwen3 | 128 | 2,969 → 1,308 | −55.9% | 9.93 → 20.72 | 31.7% |
| Qwen3 | 256 | 4,034 → 2,171 | −46.2% | 13.99 → 23.01 | 32.0% |
| Qwen3 | 512 | 4,273 → 3,451 | −19.2% | 25.31 → 26.99 | 32.2% |
| gpt-oss | 8 | 345 → 307 | −11.0% | 4.66 → 3.92 | 26.8% |
| gpt-oss | 32 | 832 → 705 | −15.3% | 6.50 → 9.25 | 29.5% |
| gpt-oss | 128 | 1,359 → 1,112 | −18.2% | 18.53 → 23.45 | 30.3% |
| gpt-oss | 256 | 2,705 → 1,206 | −55.4% | 21.46 → 43.91 | 30.5% |
| gpt-oss | 512 | 3,011 → 1,866 | −38.0% | 37.03 → 54.98 | 29.8% |

At 32 concurrent requests, Qwen3’s median TPOT fell by about 24%, while aggregate throughput rose by only 8%. At 128, the acceptance rate still hovered around 32%, yet median TPOT more than doubled. That discrepancy motivated the graph experiment below.

**How we handled 512 requests.** We required all 1,024 requests and 524,288 generated tokens in each repeat. Qwen3 lost seven requests in its first repeat and two in the first retry. We paired the [successful replacement](../results/logs/serve-spec-retry512-4142562-a0_0.out) with the [original second repeat](../results/logs/serve-spec-4138452-a0_9.out). Both original gpt-oss speculative repeats failed that check, with 501 and zero successful requests. We used the two [validated retries](../bench/serve/spec/check_retry.py) from job 4142249. The [original Qwen3](../results/spec-4138452-a0.csv) and [gpt-oss](../results/spec-4138453-a0.csv) summaries retain the incomplete rows.

### Why five drafts slow down on Qwen3

**The default CUDA graphs covered up to 83 requests decoding together.** With five drafts, Qwen3 verifies six token positions per active request. The [default server](../results/logs/vllm-server-spec-graph-a-4165154-a0_cudagraph+spec.log) captured graphs up to 498 positions. Across both runs, every recorded uniform decode step with up to 83 requests used a full graph. All 1,037 steps with 84 or more ran without one. The number decoding together can fall below the client concurrency as requests start and finish, so even at 128 concurrent requests some steps still used graphs.

We repeated the comparison on four GH200s with the same 1,024-token prompts, 512-token outputs, greedy decoding and prefix caching off. Each job ran all four settings at five loads, warming up with one request per concurrency slot and measuring twice that many. The second job changed the seed and reversed both orders. All 40 measurements completed without failed requests.

For the five-draft comparison we changed only `--max-cudagraph-capture-size`, from the default to 1,024. The [extended server](../results/logs/vllm-server-spec-graph-a-4165154-a0_cudagraph+spec+cg1024.log) captured up to 1,008 positions, enough for all 768 positions at 128 requests. We counted the target model’s dispatch decisions on one GPU, excluding warmup, prefill and mixed steps. Coverage is the share of uniform decode steps that used a graph. Each run counts equally.

![With five drafts, default graph coverage falls to 47% at 96 requests and 43% at 128. Extended coverage stays at 100% and throughput continues rising.](img/workload_graph.svg)

Mean generated tokens/s/GPU across both seeds. The last column compares the two five-draft settings using the ratio of their means.

| Concurrent requests | Ordinary decoding | 2 drafts, default | 5 drafts, default | 5 drafts, extended | Gain from extending capture |
|---:|---:|---:|---:|---:|---:|
| 32 | 1,173 | 1,378 | 1,326 | 1,349 | +1.7% |
| 64 | 1,940 | 2,059 | 1,970 | 1,974 | +0.2% |
| 80 | 2,236 | 2,272 | 2,165 | 2,150 | −0.7% |
| 96 | 2,520 | 2,599 | 1,293 | 2,356 | +82.3% |
| 128 | 3,020 | 2,958 | 1,511 | 2,774 | +83.6% |

At 128 requests, five-draft acceptance barely changed (31.6% to 32.2%). Restoring full coverage raised throughput by 81% and 86% in the two runs. The gap to ordinary decoding narrowed from 50.0% to 8.1% in this sweep. The earlier 56% loss came from a separate pair of runs. These results explain most of the slowdown at 128. We did not test extended capture at 256 or 512.

**Two drafts also avoided the drop.** Each request needs only three positions, so even 128 requests fit within the default capture range. Two drafts gave the highest mean throughput through 96 requests. At 128 they finished 2.1% below ordinary decoding on average, with one run ahead (+2.5%) and the other behind (−6.7%).

![At 128 requests, extended capture cuts five-draft median time per output token from 17.2 to 8.9 ms. Ordinary decoding has the lowest p99 at every tested load.](img/workload_graph_latency.svg)

At 128 requests, extended capture cut median time per output token from 17.2 to 8.9 ms, faster than ordinary decoding at 9.9 ms. The slowest responses still favoured ordinary decoding. Its p99 was 10.2 ms, compared with 14.3 ms for two drafts and 15.8 ms for five with extended capture. Each plotted latency is the mean of the two per-run percentiles.

[Seed 1 results](../results/spec-graph-a-4165154-a0.csv) · [Seed 2 results](../results/spec-graph-b-4165155-a0.csv) · [Job 4165154](../results/logs/spec-4165154.log) · [Job 4165155](../results/logs/spec-4165155.log) · [Run and validate the experiment](../bench/README.md#does-eagle-3-run-out-of-cuda-graphs)

#### Checking the boundary in the dispatch traces

The [worker probe](../bench/serve/spec/graph_worker.py) recorded the number of active requests and the selected graph mode before each target-model forward pass. The [client](../bench/serve/spec/graph_client.py) took snapshots after warmup and after the final response. For a uniform five-draft step we checked that the recorded unpadded token count was six times the active batch size. This measures dispatch decisions, not time inside individual GPU kernels.

| Concurrent requests | Positions if all decode together | Default coverage, seed 1 / 2 | Extended coverage, seed 1 / 2 | Throughput change, seed 1 / 2 |
|---:|---:|---:|---:|---:|
| 32 | 192 | 100.0% / 100.0% | 100.0% / 100.0% | +0.7% / +2.7% |
| 64 | 384 | 100.0% / 100.0% | 100.0% / 100.0% | −1.7% / +2.1% |
| 80 | 480 | 100.0% / 100.0% | 100.0% / 100.0% | −4.2% / +3.0% |
| 96 | 576 | 46.2% / 48.5% | 100.0% / 100.0% | +84.8% / +79.9% |
| 128 | 768 | 41.6% / 45.2% | 100.0% / 100.0% | +81.1% / +86.1% |

At 80 requests the two runs disagreed on the sign of the throughput change. At 96 and 128, both gained at least 79%. For the five-draft default, all seven observed steps at exactly 83 active requests used graphs. All 15 at exactly 84 fell back. This pins the transition to the active batch size even though the client sweep jumps directly from 80 to 96.

For throughput at 128, ordinary decoding led both five-draft settings. For median TPOT, shortening the draft and extending capture were close (8.95 and 8.91 ms). The difference between them is too small to rank reliably with two repeats.

### Six paired repeats on gpt-oss at low load

In the first gpt-oss repeat, EAGLE-3 lost throughput at both 8 and 32 requests. In the second it gained throughput at both. Averaging just those two runs hid how much the result changed between them. We ran four more at 8 and 32 concurrent requests, using the same seed for both methods in each pair. One new job ran the baseline first and the other ran EAGLE-3 first. Each dot below is the percentage change from that repeat’s baseline. A positive value means more throughput in the left panel and a longer wait between output tokens in the right panel.

![Paired changes in throughput and median time per output token with EAGLE-3 across six repeats at 8 and 32 requests](img/workload_lowload.svg)

| Concurrent requests | Mean tokens/s/GPU, baseline → EAGLE-3 | Repeats with higher throughput | Mean of per-run median time per output token | Repeats with lower median time per output token |
|---:|---:|---:|---:|---:|
| 8 | 389.9 → 388.7 (−0.3%) | 4 of 6 | 4.67 → 3.66 ms | 6 of 6 |
| 32 | 1,000.8 → 879.6 (−12.1%) | 1 of 6 | 6.52 → 7.22 ms | 5 of 6 |

At 8 requests, tokens arrived faster within a response in every repeat. The average reduction in median time per output token was about 22%. Throughput was more variable. The median paired gain was 5.7%, but a 39% loss in the first repeat left mean throughput almost unchanged. At 32 requests the baseline had higher throughput in five of six repeats. EAGLE-3 usually reduced median time per output token there too, but in the first repeat it rose from 6.41 to 13.01 ms. All six repeats are included. For this workload, the clearest reason to use EAGLE-3 is the shorter wait between output tokens at 8 concurrent requests. At 32, the baseline delivered more tokens per GPU on average. [Original benchmark logs](../results/logs) · [Repeats 3–4](../results/spec-lowload-a-4145093-a0.csv) · [Repeats 5–6](../results/spec-lowload-b-4145094-a0.csv)

#### How sensitive was the result to the first run?

The table compares EAGLE-3 with the matching baseline in each repeat. Negative TPOT changes mean shorter waits between output tokens. The first two pairs came from the original sweep. The [follow-up jobs](../bench/serve/spec/run.sbatch) swapped which method ran first.

| Seed | First method | 8 requests, throughput | 8 requests, TPOT | 32 requests, throughput | 32 requests, TPOT |
|---:|---|---:|---:|---:|---:|
| 1 | EAGLE-3 | −39.1% | −14.4% | −56.9% | +103.0% |
| 2 | EAGLE-3 | +7.9% | −17.4% | +31.2% | −16.4% |
| 3 | Ordinary | +5.0% | −22.7% | −19.5% | −0.6% |
| 4 | Ordinary | +8.6% | −32.8% | −17.0% | −1.9% |
| 5 | EAGLE-3 | −3.3% | −18.9% | −0.5% | −4.0% |
| 6 | EAGLE-3 | +6.3% | −23.9% | −4.2% | −13.0% |

The first eight-request pair had a p99 first-token wait of 2.68 seconds for [ordinary decoding](../results/logs/serve-spec-4138453-a0_10.out) and 4.41 seconds for [EAGLE-3](../results/logs/serve-spec-4138453-a0_0.out). The other five pairs all stayed below 0.4 seconds at that load. Each run measured just 16 requests, so a few slow starts could dominate the elapsed time. The counters do not establish why those starts were slow.

At 32 requests the median paired throughput change was −10.0%. Even with ordinary decoding run first, EAGLE-3 lost 19.5% and 17.0% in seeds 3 and 4. That makes the order of the two methods an insufficient explanation for the observed loss.

To regenerate the seven workload figures, run `python -m bench.plot_serving_workloads` from the repository root with Matplotlib installed.

## Follow-up experiments on Qwen3 (Alexandros)

The following protocols describe submitted jobs. Their results are separate from the measurements above.

**Completed 14 December.** The three studies below use two seeds per configuration. For routing and mixed prompts, the results identify which submissions replaced failed attempts. Run `python3 -m bench.plot_serving_workloads` from the project root with Matplotlib 3.11.2 to regenerate all ten figures, including the three below. To regenerate just the follow-ups, run `python3 -c "from bench.plot_serving_workloads import routing, mixed, fp8; routing(); mixed(); fp8()"`.

### Does prefix locality outweigh replica imbalance?

The shared-prefix test gave every request the same warm prefix. With four copies, each replica could eventually cache that one passage. We therefore use 512 prefixes of 768 tokens and compare uniform demand with a workload where 35% of requests use one prefix. Each request ends with a distinct 256-token suffix and generates 512 tokens. Each GPU has a 24 GiB KV budget to make cache capacity relevant.

| Layout or policy | Where a request goes | Question |
|---|---|---|
| TP4 | One copy across four GPUs | How does one shared cache perform? |
| Round-robin | Next replica in rotation | What does even request assignment cost in duplicate cache entries? |
| Least loaded | Replica with the fewest outstanding requests | Does balancing the queue protect tail latency? |
| Prefix hash | Fixed home replica for each prefix | Do extra cache hits offset a hot replica? |
| Bounded affinity | Home unless it has at least eight more requests than the least busy replica | Can overflow preserve most hits while reducing queues? |

Each policy receives the same request sequence within a seed, with 256 requests in flight across the node. A unique cache salt isolates each point. After 768 warmups, we measure 1,536 requests. We compare the fraction of input tokens reused, throughput per GPU, p99 queue time, TTFT and TPOT, and the busiest replica’s average outstanding requests relative to the replica mean. The non-streaming client uses server timings for queue and decode. Compare within this test because the earlier latency sweep timed streams at the client.

[Routing protocol and summary commands](../bench/README.md#prefix-routing-across-replicas) · [Routing implementation](../bench/serve/traffic/routing.py) · Jobs 4172887 and 4172888

#### Routing results

**One four-GPU copy delivered the most tokens per second under both demand patterns.** TP4 beat the fastest replica policy by 33% under uniform demand and 32% with a hot prefix. Among the four-copy policies, sending requests to the least loaded replica maximised throughput in both seeds. The best policy for first-token latency depended on how often the same prefix appeared.

![Prefix hashing retains high cache reuse as demand concentrates, but its p99 first-token wait doubles. TP4 leads throughput in both workloads.](img/workload_routing.svg)

The table averages the two runs, including each run’s p99. Reuse counts cached input tokens. Load is the busiest replica’s time-averaged number of outstanding requests divided by the replica mean. TP4 has one queue.

| Demand | Policy | Tokens/s/GPU | Reuse | Load | p99 queue (ms) | p99 TTFT (ms) | p99 TPOT (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Uniform | TP4 | **5,040** | 63.9% | — | 615 | 761 | 12.5 |
| Uniform | Round-robin | 3,719 | 23.8% | 1.03× | 602 | 889 | 18.4 |
| Uniform | Least loaded | 3,785 | 24.8% | 1.01× | 601 | 866 | 16.8 |
| Uniform | Prefix hash | 3,565 | 64.0% | 1.09× | 162 | **460** | 19.7 |
| Uniform | Bounded affinity | 3,502 | 34.1% | 1.04× | 350 | 681 | 18.7 |
| Hot | TP4 | **5,168** | 62.3% | — | 708 | 860 | 12.2 |
| Hot | Round-robin | 3,839 | 38.1% | 1.03× | 455 | 766 | 17.9 |
| Hot | Least loaded | 3,927 | 37.9% | 1.01× | 452 | 751 | 16.3 |
| Hot | Prefix hash | 3,104 | 62.5% | 2.60× | 618 | 931 | 25.1 |
| Hot | Bounded affinity | 3,604 | 43.8% | 1.04× | 299 | **615** | 18.2 |

With uniform demand, hashing cut p99 TTFT from 866 to 460 ms relative to least-loaded routing, at a 6% throughput cost. When 35% of requests shared one prefix, hashing still reused 62.5% of input tokens, but the busiest replica carried 2.60 times the mean load. Its p99 queue time rose from 162 to 618 ms. Both seeds showed the same reversal in first-token latency.

Letting requests overflow to another replica under skew recovered 16% throughput and cut p99 TTFT by 34% relative to hashing. Compared with least-loaded routing, bounded affinity traded 8% of throughput for an 18% shorter p99 first-token wait. This comparison holds the whole node at 256 outstanding requests. The [single-copy scaling test](#gpus-per-model-copy-alexandros) gave each copy the full 256.

Both original jobs disconnected in warmup after the hot hash workload. We increased the server’s HTTP idle timeout from 5 to 60 seconds so it outlasted the client’s 15-second connection pool. Only the completed retries, [seed 1 · 4180021](../results/routing-4180021-a0.csv) and [seed 2 · 4180022](../results/routing-4180022-a0.csv), contribute to these results. Each recorded all 15,360 measured requests.

### Do long prefills interrupt short responses?

We replay 800 arrivals at an average of 12 requests/s on TP4 with prefix caching off. Each response has 128 tokens. We extend the same subset of 256-token prompts to 16,384 tokens across all three budgets. Each larger mix retains the previous long requests. The client records launch delay to distinguish a late sender from a slow server.

| Long share | Short requests | Long requests | Mean input tokens/request |
|---:|---:|---:|---:|
| 0% | 800 | 0 | 256 |
| 5% | 760 | 40 | 1,062.4 |
| 10% | 720 | 80 | 1,868.8 |
| 25% | 600 | 200 | 4,288 |

The main comparison is the change in short-request p99 ITL from the all-short control at each budget. We also measure each request’s longest pause and the p99 wait for the first token, separately for short and long prompts. Comparing 2,048, 8,192 and 32,768 scheduled tokens per step at a fixed mix holds the offered work constant. Comparing different mixes increases the input work as well as the share of long requests. At 5% long prompts, only 40 long requests contribute to each run’s tail estimate.

[Mixed workload protocol and summary commands](../bench/README.md#mixed-prompt-lengths-and-streaming-interference) · [Streaming implementation](../bench/serve/traffic/mixed.py) · Jobs 4172890 and 4172891

#### Streaming results

**At 25% long prompts, 8,192 tokens per step gave the best balance of throughput and short-request latency.** It completed 11.80 of the offered 12 requests/s, close to 11.82 at 32,768, while reducing the short-request p99 token gap from 204 to 109 ms. The 2,048 budget kept gaps smaller once a response began, but users at the 99th percentile waited 27.27 seconds for the first token.

![For short requests the 2,048 budget produces a long startup delay at 25% long prompts. The 32,768 budget produces the longest mid-response pauses.](img/workload_mixed.svg)

The lines show the mean of the two seeds for short requests. Vertical bars span the two observations. The first panel pools token gaps within each run. The second takes the longest pause in each response and then the p99 across responses. The third uses a logarithmic scale.

| Tokens/step | Short p99 gap at 0% long | 5% | 10% | 25% | Increase from 0% to 25% |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 12.3 ms | 55.6 ms | 62.5 ms | 64.1 ms | +51.9 ms |
| 8,192 | 12.2 ms | 50.2 ms | 95.2 ms | 109.5 ms | +97.2 ms |
| 32,768 | 12.5 ms | 16.0 ms | 116.8 ms | 204.4 ms | +191.9 ms |

At 5% long prompts, the largest budget gave a p99 gap of just 16 ms, yet the p99 of each response’s longest pause reached 229 ms. Rare interruptions can affect many responses while accounting for less than 1% of token gaps. The 10% result for this budget varied widely between seeds (51.5 and 182.1 ms). At 25% both measured about 204 ms.

**At 25% long prompts**, the two larger budgets had similar first-token waits for both prompt lengths. Moving from 32,768 to 8,192 cut the short-request p99 longest pause by 59%. Long requests also benefited, with p99 token gaps falling from 356 to 112 ms.

| Tokens/step | Completed/s | Short p99 TTFT | Long p99 TTFT | Short p99 longest pause | Long p99 longest pause |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 8.36 | 27.27 s | 27.96 s | 158 ms | 158 ms |
| 8,192 | 11.80 | 1.01 s | 1.12 s | 157 ms | 157 ms |
| 32,768 | 11.82 | 1.03 s | 1.17 s | 382 ms | 382 ms |

Completion rates include the time to drain the queue. Even at 2,048, the short-request p99 client launch delay stayed below 2.1 ms in both heavy-mix runs. The time spent waiting after dispatch accounts for the long startup delay.

[Seed 1 · 4172890](../results/mixed-4172890-a0.csv) and [seed 2 · 4180023](../results/mixed-4180023-a0.csv) each completed 9,600 measured requests. The first attempt at seed 2 (4172891) stopped when vLLM delivered several token IDs in one event. On retry we assigned those tokens their shared client arrival time and recorded each bundle. Of 1,219,200 token gaps in the retry, 261 (0.021%) fell within a bundle. Excluding those gaps changed any class’s p99 by at most 0.01 ms. Reprocessing seed 1 reproduced all 21 original rows.

### FP8 weights at TP1 and TP2

**FP8 improved throughput per GPU by 47.4% at TP1 and 8.2% at TP2.** One FP8 copy on a single GH200 generated 8,130 tokens/s. A second GPU raised the copy’s throughput to 11,343 tokens/s (+40%) and reduced p99 time per output token from 30.6 to 21.4 ms. For this workload TP1 made the most efficient use of each GPU, while TP2 served one busy copy faster.

![FP8 improves throughput and reduces first-token latency most at TP1, where BF16 nearly fills the KV cache.](img/workload_fp8.svg)

We compared the released `Qwen/Qwen3-30B-A3B-FP8` checkpoint with a fresh BF16 control on the same node at each TP size. The expert slices are 768 and 384 elements wide, so they fit six or three native 128-wide scale blocks. The [TP4 plugin experiment](#fp8-weights-under-tp4-through-our-plugin) needed smaller blocks for 192-wide slices. Here we used stock vLLM, CUDA graphs, the base tokenizer and default KV precision, with prefix caching and expert parallelism off.

Each run used a fresh server, 256 warmups and 512 measured requests at concurrency 256, with 1,024 distinct-prefix input tokens and 512 output tokens. We reversed the precision order for the second seed. The table gives means of the two runs. The throughput gains above average the paired FP8/BF16 ratios.

| GPUs | Weights | Tokens/s/copy | Tokens/s/GPU | Median TTFT (ms) | p99 TTFT (s) | Median TPOT (ms) | p99 TPOT (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | BF16 | 5,517 | 5,517 | 2,081 | 10.57 | 34.2 | 57.3 |
| 1 | FP8 | 8,130 | **8,130** | 615 | 4.97 | 29.7 | 30.6 |
| 2 | BF16 | 10,487 | 5,243 | 482 | 4.13 | 22.9 | 23.4 |
| 2 | FP8 | **11,343** | 5,672 | 571 | 4.04 | 21.0 | 21.4 |

The paired throughput gains were 47.2% and 47.5% at TP1, and 8.1% and 8.2% at TP2. At TP2 the median first-token wait **increased** from 482 to 571 ms even as p99 fell slightly. A throughput gain alone would miss that cost.

#### Why was the gain larger at TP1?

With 256 requests, up to 256 × (1,024 + 512) = 393,216 token positions could be live if all requests reached full length together. The [TP1 BF16 server](../results/logs/fp8-tp1-4172905-a0-bf16-r1.server) had space for 293,104 KV tokens. Both BF16 runs sampled at least 99.9% cache use. FP8 freed enough memory for [526,064](../results/logs/fp8-tp1-4172905-a0-fp8-r1.server) and [596,400](../results/logs/fp8-tp1-4172905-a0-fp8-r2.server) tokens, and sampled use peaked at 71.9% and 59.3%. The figure averages each run’s highest logged value across warmup and measurement.

At TP2, even BF16 had room for 1,199,968 tokens and peaked at 28% usage. The larger TP1 gain is consistent with reduced cache pressure. Changing weight precision changes both memory availability and computation, so these measurements cannot isolate the two effects. A comparison with a fixed KV allocation would separate them more directly. The runs measure serving speed and latency only. They do not assess answer quality.

[TP1 · 4172905](../results/fp8-tp1-4172905-a0.csv) · [TP2 · 4172906](../results/fp8-tp2-4172906-a0.csv) · [Benchmark and checks](../bench/serve/tp/fp8.py) · [Reproduction steps](../bench/README.md#qwen3-fp8-weights-per-copy)

## Measurement notes

### First repeats are slower

Across all real-text jobs the first repeat at 32 requests at once is the slower one in 27 of 37 pairs: by 6% on average for Mixtral, 5% for gpt-oss-120b and 2% for Qwen3, and up to 30% in the worst case. At 256 the first repeat is slower in 5 of 41 pairs. It is the first benchmark after a server starts, and it warms up with only 32 requests.

The cause is not kernel compilation: the compile warnings in the server logs are stamped during the warm-up wave, before measurement starts. Aligning the per-GPU power logs with the benchmark shows the slow repeats losing 1.3 to 3 s to a stall with all four GPUs idle, right after the warm-up wave; the server log is silent during it. For gpt-oss-120b such stalls are not limited to the first repeat: all four GPUs are idle for 16–41% of the measured time at every load except 512 requests at once, which is why its numbers are noisy. Conclusions in this document rest on the 256 and 512 points.

### Dead ends kept in the logs

- Job 4083698 failed in 19 s: a non-executable `env` file in `~/.local/bin` shadowed the real one; the script now calls `/usr/bin/env`.
- Job 4084308: the benchmark client needs pandas for its own prompt files and the container has none; it is now installed to scratch and checked before any server starts.
- Job 4088248: FP8 and INT4 weights do not load with TP=4 (see Precision).
- The first serving number in `docs/results.md` (1,922 tokens/s per GPU) had no warm-up and 512 requests at once, so it is not comparable with the numbers here.

## Progress log

| Status | Item | Notes |
|---|---|---|
| done | Sweep harness | `bench/serve/sweep.sh`: several settings per job, warm-up, repeats, failed points kept as rows |
| done | CUDA graphs | 1.5× to 5.8× on random-token prompts, 1.5× to 7.5× on real text |
| done | TP against EP | EP is 6–17% slower on one node, on both models |
| done | Real-text prompts | chunks of War and Peace cut with each model's tokenizer; conclusions unchanged |
| done | Precision, Qwen3 | FP8 KV cache +4%; FP8 and INT4 weights only load with EP |
| done | Chunked prefill, Qwen3 | default budget is right; a smaller one costs 37% |
| done | Batching, both models | throughput stops growing between 256 and 512 requests at once |
| done | Precision and chunked prefill, Mixtral | FP8 KV cache +3%, inside the noise; default prefill budget is right |
| done | Unoptimised number on real-text prompts | Qwen3 1,160, Mixtral 1,561 at 256 requests at once |
| done | Best combination | Qwen3 4,030 (3.5× unoptimised), Mixtral 2,446 (1.6×); the larger prefill budget adds nothing to the FP8 KV cache |
| done | Attention backends, both models | the default (FlashAttention) is the fastest or level; nothing to gain |
| done | Peak throughput, both models | Qwen3 4,484 and Mixtral 2,843, with the FP8 KV cache at 512 requests at once, 3 repeats |
| done | Unoptimised server at 512 requests at once | Qwen3 2,410, Mixtral 2,364: the peaks are 1.9× and 1.2× the unoptimised server at the same load |
| done | Larger model (`openai/gpt-oss-120b`) | runs with TP=4; 3,752 at 1,024 requests at once; CUDA graphs 2.5×; EP and FP8 KV cache do not help; its numbers are noisier than the other models' |
| done | gpt-oss-120b with 3 repeats | EP −7% and −4%, FP8 KV cache −3% and −5% at 256 and 512 requests at once: neither helps |
| done | CUDA graphs up to batch 1,024, Qwen3 (#8) | +23% at 1,024 requests at once, no new peak (4,188 against 4,200 at 512) |
| done | vLLM expert load balancing (EPLB), Qwen3 (#10) | experts moved 10 times, balance up, throughput down 3% against plain EP |
| done | EPLB, Mixtral (#10) | EP −16% against TP at 256 requests at once; EPLB moved experts 11 times and changed nothing |
| done | Long prompts (16,384 tokens), Qwen3 (#12) | 444 tokens/s per GPU at 256 requests at once; FP8 KV cache +11% and the first-token wait falls from 20 s to 2.2 s |
| done | CUDA graphs up to batch 1,024, Mixtral (#8) | +3% at 1,024 requests at once; 2,954 is Mixtral's best so far |
| done | Uniform-routing control (#9) | EP still trails TP with routing even on average (Qwen3 −4%, Mixtral −16%); the step-by-step imbalance left by random routing (4.4% and 8.5%) may explain all of Qwen3's gap and half of Mixtral's |
| done | Four engines with an all-to-all (DP + EP) (#9) | Qwen3 −5%, Mixtral −18% against TP at 256 requests at once; level with vLLM's default EP |
| done | Per-expert load and load-aware placement maps (#10) | Qwen3's busiest GPU carries 1.4× the average expert load; our placement brings it to 1.07× on unseen steps |
| done | FP8 weights under TP=4 through our vLLM plugin (#11) | loads and gives coherent text, but 13–15% slower than BF16 TP |
| found | vLLM has no tuned MoE kernel settings for GH200 | every BF16 run used the fallback settings |
| done | vLLM's H200 MoE kernel settings on the GH200 | Mixtral +5% at 512 requests at once (3,013 with the FP8 KV cache, its best); Qwen3 no gain and noisier |
| done | Long prompts, Mixtral (#12) | 263 tokens/s per GPU at 256 requests at once; FP8 KV cache +6% and the first-token wait falls from 63 s to 4.9 s |
| done | Serving runs with the load-aware placement, Qwen3 (#10) | EP +2% at 256 and +4% at 32 requests at once; still 5% behind TP |
| done | One engine per GPU at high load, both models | Qwen3: DP attention +10% and DP attention + EP +6% over TP at 512 requests at once; Mixtral 4 engines + EP −16% at every load |
| done | EP over two nodes (8 engines, Slingshot) | against one node at the same load per engine: Qwen3 −53 to −60%, Mixtral −31 to −45% |
| done | Final numbers in one job per model | Qwen3 5,133 (DP attention + FP8 KV cache, 512 at once), 2.2× unoptimised; Mixtral 3,105 (1,024 at once), 1.09× |
| done | Largest model: Qwen3-235B-A22B (FP8, 239 GB) | loads with TP=4 in stock vLLM; 1,389 tokens/s per GPU at 512 at once with the FP8 KV cache (+24%); EP and kernel settings change nothing |
| done | DP attention for Mixtral and Qwen3-235B | Mixtral +10% at 1,024 at once, +4% over its best setting at 512; Qwen3-235B 1,474 (+4% over TP with FP8 KV cache), 2.3× unoptimised |
| done | GH200 MoE kernel tuning with vLLM's method | the tuned settings are 4–14% slower in serving than vLLM's fallback; the H200's gain Mixtral 6%. Not contributed upstream |
| done | Qwen3-235B-A22B unoptimised server | 642 at 512 requests at once: best setting 2.2×, CUDA graphs 1.7× |
| done | Network cost model (`theory/serve_comm.py`) | 0.21 ms per inter-node exchange, 2 per MoE layer, fits Qwen3 and Mixtral on 2 nodes; bytes explain 8–31% |
| done | 4 nodes, imbalance test, 2-node repeats | 4 nodes 18.0–24.1 ms extra per step against 10.8–14.8 predicted (latency per exchange doubles); g16 1.5–4.8 ms above g4 there, confirmed by a repeat (4179962, 4179963); imbalance prediction holds for g1 and g16 at 32 per GPU, not g2 |
| done | Granularity sweep g1–g16, training shapes, 1 and 2 nodes | two nodes add 7.2–8.5 ms per step, no trend in g, against 8.4 predicted before the run; 1 GPU flat across g (±3%); EP penalty on 1 node falls from −7% (g1) to +1% (g16) with the load imbalance |
| to do | FP8 weights with FP8 KV cache (EP) | not run |
| to do | Prefix caching, throughput at a latency target, GPUs per model copy *(Alexandros)* | prefix-caching scripts on `feat/serving-workloads`, no results yet |
| done | Update to the preceding item | [Prefix caching](#prefix-caching-alexandros), [latency targets](#throughput-at-a-latency-target-alexandros) and [GPUs per copy](#gpus-per-model-copy-alexandros) now have results. Shared prefixes raised throughput by 29% on Qwen3 and 39% on Mixtral. |
| done | Speculative decoding | Qwen3 gained 27% at 8 concurrent requests. On gpt-oss, median time per output token fell in all six repeats at that load. |
| done | Qwen3 graph coverage with EAGLE-3 | Extending capture raised five-draft throughput by 82% at 96 requests and 84% at 128. Ordinary decoding remained faster at both loads. |
| done | Prefix routing across replicas | [TP4 led throughput under both demand patterns](#routing-results). Jobs 4180021 and 4180022. |
| done | Mixed short and long prompts | [The 8,192 budget kept pauses shorter than 32,768 at 25% long prompts](#streaming-results). Jobs 4172890 and 4180023. |
| done | FP8 weights at TP1 and TP2 | [Native blocks fit both layouts](#fp8-weights-at-tp1-and-tp2). Jobs 4172905 and 4172906. |

## Next steps

1. Serving section of `report.md`, built from the Summary, the lever overview and sections 5–6.
2. Alexandros's workloads (GPUs per copy, prefix caching, latency target) into [Pending results](#pending-results).

**15 Dec update.** Item 2 is complete in [Workload results](#workload-results-alexandros). Each study links to its own CSVs. The [raw workload logs](../results/logs) include the server logs and compressed request records for the routing and streaming replays.

Raw logs are in `results/logs` (`serve-<job>_<i>.out` per point, `serve-<job>_<setting>_c<conc>_r<rep>.out` from job 4113448 on, `vllm-server-<job>_<setting>.log`, `gpu-<job>_<setting>.csv`), all serving runs in `results/serve.csv`.
