# Serving results so far

LSAIE Track A · serving status · 3 Dec 2026 · deadline 20 Dec

Serving work by Theo unless marked otherwise. The charts are drawn from `results/serve.csv` by `python3 bench/plot_serve.py`. Training results are in `docs/results.md`.

**Question:** how fast can one Clariden node (4 GPUs) serve a released MoE model, and which optimisations help? We compare a fine-grained model (Qwen3-30B-A3B: 128 experts of width 768, 8 active per token) with a coarse one (Mixtral-8x7B: 8 experts of width 14,336, 2 active per token).

All numbers are generated tokens/s per GPU from `vllm bench serve` (vLLM 0.27.1): 1,024 tokens in, 512 out, all 4 GPUs serving one copy of the model. A fixed number of requests is kept in flight ("requests at once"); that many requests warm the server up, then twice that many are measured. Every point is the mean of 2 repeats with different prompts unless stated.

## Progress

| Status | Item | Notes |
|---|---|---|
| done | Sweep harness | `bench/serve/sweep.sh`: several settings per job, warm-up, repeats, failed points kept as rows |
| done | CUDA graphs | 1.5× to 5.8× |
| done | TP against EP | EP is 6–17% slower on one node, on both models |
| done | Real-text prompts | chunks of War and Peace cut with each model's tokenizer; conclusions unchanged |
| done | Precision, Qwen3 | FP8 KV cache +4%; FP8 and INT4 weights only load with EP |
| done | Chunked prefill, Qwen3 | default budget is right; a smaller one costs 37% |
| done | Batching, both models | throughput stops growing between 256 and 512 requests at once |
| in progress | Precision and chunked prefill, Mixtral | job 4092024 queued |
| to do | Unoptimised number on real-text prompts | so far only measured on random-token prompts |
| to do | Best combination | FP8 KV cache with the larger prefill budget; FP8 weights with FP8 KV cache |
| to do | Rerun Qwen3 at 512 requests at once | the two repeats differ by 15% |
| to do | Attention backends, larger model (`openai/gpt-oss-120b`) | not started |
| to do | Prefix caching, throughput at a latency target, GPUs per model copy *(Alexandros)* | prefix-caching scripts on `feat/serving-workloads`, no results yet |

## CUDA graphs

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
- Every later comparison is made on top of CUDA graphs.

## TP against EP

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

## Precision, Qwen3-30B-A3B

Each setting on its own against TP with CUDA graphs in the same job (1,170 tokens/s per GPU at 32 requests at once, 3,894 at 256). Real-text prompts.

![Change in tokens/s per GPU for each serving setting on Qwen3-30B-A3B](img/serve_levers.svg)

| Setting | 32 at once | vs reference | 256 at once | vs reference | Weights on disk |
|---|---|---|---|---|---|
| Reference (TP, BF16) | 1,170 | – | 3,894 | – | 61 GB |
| FP8 KV cache | 1,163 | −1% | 4,068 | +4% | 61 GB |
| EP, BF16 weights | 1,089 | −7% | 3,625 | −7% | 61 GB |
| EP + FP8 weights (`Qwen/Qwen3-30B-A3B-FP8`) | 1,224 | +5% | 3,843 | −1% | 32 GB |
| EP + INT4 weights (`RedHatAI/Qwen3-30B-A3B-quantized.w4a16`) | 1,193 | +2% | 3,562 | −9% | 17 GB |

- **The FP8 KV cache is the best setting so far: 4,068 tokens/s per GPU.** Both repeats gain (+4.7% and +4.3%). It makes no difference at 32 requests at once.
- **Quantised weights cannot be cut four ways.** Both checkpoints store their scaling factors in blocks of 128 along the expert width. TP=4 cuts Qwen3's 768-wide experts into slices of 192, which is not a multiple of 128, and vLLM refuses to load the model (smoke job 4088248, logs kept). EP keeps experts whole, so it is the only way to serve these checkpoints on 4 GPUs.
- **FP8 weights are faster than BF16 in the same EP layout** (+12% at 32, +6% at 256), but EP costs 7%, so against the TP reference the net is +5% and −1%.
- **INT4 weights are not faster than FP8** at either load. They only save memory.
- Output quality of the quantised checkpoints was not measured.

Mixtral-8x7B: no released FP8 or INT4 checkpoint was found. FP8 KV cache: TBD (job 4092024).

## Chunked prefill, Qwen3-30B-A3B

vLLM reads new prompts in chunks, at most a fixed number of prompt tokens per step, so that requests already generating are not stalled. The default budget in our setup is 8,192 tokens. Same job and reference as above; the bars are in the chart above.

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

Mixtral-8x7B: TBD (job 4092024).

## Batching

One server per model, TP=4 with CUDA graphs, real-text prompts, from 32 to 1,024 requests at once.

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
- The Qwen3 number at 512 is not reliable: the repeats gave 4,498 and 3,866. All other points agree within 3%.
- At 1,024 Qwen3 loses 18% against 512 while Mixtral stays level. Not explained.
- At 1,024 a few requests failed in the first repeat with dropped connections (8 of 2,048 for Qwen3, 22 of 2,048 for Mixtral). The server logs show no error.
- From 512 requests at once the prompts are reused within a run (758 prompts for Qwen3, 838 for Mixtral); prefix caching is off, so a repeated prompt costs the same.
- Qwen3 is 55–64% faster than Mixtral up to 256 requests at once. The models differ in more than expert size, so this is not a pure granularity comparison.

## Unoptimised and best numbers

| Model | Unoptimised | Best so far | Setting |
|---|---|---|---|
| Qwen3-30B-A3B | 1,341 (random-token prompts) | 4,068 | TP=4, CUDA graphs, FP8 KV cache, 256 requests at once |
| Mixtral-8x7B | 1,588 (random-token prompts) | 2,369 | TP=4, CUDA graphs, 256 requests at once |

Unoptimised on real-text prompts: TBD. Best combination of settings: TBD.

## Dead ends kept in the logs

- Job 4083698 failed in 19 s: a non-executable `env` file in `~/.local/bin` shadowed the real one; the script now calls `/usr/bin/env`.
- Job 4084308: the benchmark client needs pandas for its own prompt files and the container has none; it is now installed to scratch and checked before any server starts.
- Job 4088248: FP8 and INT4 weights do not load with TP=4 (see Precision).
- The first serving number in `docs/results.md` (1,922 tokens/s per GPU) had no warm-up and 512 requests at once, so it is not comparable with the numbers here.

## Next steps

1. Mixtral precision and chunked prefill (job 4092024), then the TBD rows above.
2. Rerun Qwen3 at 512 requests at once.
3. Attention backends on both models; smoke test of `openai/gpt-oss-120b`.
4. FP8 weights at TP=2 or TP=1, where the slices stay a multiple of 128, together with Alexandros's GPUs-per-copy runs.
5. Serving section of `report.md`.

Raw logs are in `results/logs` (`serve-<job>_<i>.out` per point, `vllm-server-<job>_<setting>.log`, `gpu-<job>_<setting>.csv`), all serving runs in `results/serve.csv`.
