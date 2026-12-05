# Serving results so far

LSAIE Track A · serving status · 5 Dec 2026 · deadline 20 Dec

Serving work by Theo unless marked otherwise. The charts are drawn from `results/serve.csv` by `python3 bench/plot_serve.py`. Training results are in `docs/results.md`.

**Question:** how fast can one Clariden node (4 GPUs) serve a released MoE model, and which optimisations help? We compare a fine-grained model (Qwen3-30B-A3B: 128 experts of width 768, 8 active per token) with a coarse one (Mixtral-8x7B: 8 experts of width 14,336, 2 active per token), and add a larger fine-grained one (gpt-oss-120b: 128 experts, 4 active per token, 4-bit weights).

All numbers are generated tokens/s per GPU from `vllm bench serve` (vLLM 0.27.1): 1,024 tokens in, 512 out, all 4 GPUs serving one copy of the model. A fixed number of requests is kept in flight ("requests at once"); that many requests warm the server up, then twice that many are measured. Every point is the mean of 2 repeats with different prompts unless stated.

## Progress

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
| to do | gpt-oss-120b with more repeats | repeats differ by up to 30%, so the EP and FP8 KV cache results are not firm |
| to do | FP8 weights with FP8 KV cache (EP) | not run |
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
- On real-text prompts, measured later in jobs 4101746 and 4101748, the gain is 7.5× and 3.4× for Qwen3 and 3.4× and 1.5× for Mixtral (see Unoptimised and best numbers).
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

## Precision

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

- **The FP8 KV cache is the best setting so far: 4,068 tokens/s per GPU.** Both repeats gain (+4.7% and +4.3%). It makes no difference at 32 requests at once.
- **Quantised weights cannot be cut four ways.** Both checkpoints store their scaling factors in blocks of 128 along the expert width. TP=4 cuts Qwen3's 768-wide experts into slices of 192, which is not a multiple of 128, and vLLM refuses to load the model (smoke job 4088248, logs kept). EP keeps experts whole, so it is the only way to serve these checkpoints on 4 GPUs.
- **FP8 weights are faster than BF16 in the same EP layout** (+12% at 32, +6% at 256), but EP costs 7%, so against the TP reference the net is +5% and −1%.
- **INT4 weights are not faster than FP8** at either load. They only save memory.
- Output quality of the quantised checkpoints was not measured.

### Mixtral-8x7B

No released FP8 or INT4 checkpoint was found, so only the FP8 KV cache is tested. Reference in the same job: 726 tokens/s per GPU at 32 requests at once, 2,352 at 256.

![Change in tokens/s per GPU for each serving setting on Mixtral-8x7B](img/serve_levers_mixtral.svg)

| Setting | 32 at once | vs reference | 256 at once | vs reference |
|---|---|---|---|---|
| Reference (TP, BF16) | 726 | – | 2,352 | – |
| FP8 KV cache | 674 | −7% | 2,418 | +3% |

- **The FP8 KV cache gains 3% at 256 requests at once**, in both repeats (+3.1% and +2.6%). That is at the edge of the run-to-run noise, and smaller than on Qwen3 (+4%).
- The −7% at 32 comes from one slow repeat (611 and 736 against 720 and 731), so it is not a reliable loss.

## Chunked prefill

vLLM reads new prompts in chunks, at most a fixed number of prompt tokens per step, so that requests already generating are not stalled. The default budget in our setup is 8,192 tokens. Same jobs and references as in Precision; the bars are in the two charts above.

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

## Batching

One server per model, TP=4 with CUDA graphs, real-text prompts, from 32 to 1,024 requests at once. The gpt-oss-120b numbers are in its own section below.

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
- The Qwen3 number at 512 is not reliable: the repeats gave 4,498 and 3,866. All other points agree within 3%. It was measured again with 3 repeats, see Peak throughput.
- At 1,024 Qwen3 loses 18% against 512 while Mixtral stays level. Not explained.
- At 1,024 a few requests failed in the first repeat with dropped connections (8 of 2,048 for Qwen3, 22 of 2,048 for Mixtral). The server logs show no error.
- From 512 requests at once the prompts are reused within a run (758 prompts for Qwen3, 838 for Mixtral); prefix caching is off, so a repeated prompt costs the same.
- Qwen3 is 55–64% faster than Mixtral up to 256 requests at once. The models differ in more than expert size, so this is not a pure granularity comparison.

## Peak throughput

256 and 512 requests at once, with and without the FP8 KV cache, 3 repeats each, both servers in one job (4108481). This repeats the noisy 512 point above and tests the best setting at the load where throughput peaks.

![Tokens/s per GPU at 256 and 512 requests at once, with and without the FP8 KV cache](img/serve_peak.svg)

Qwen3-30B-A3B:

| Requests at once | CUDA graphs | + FP8 KV cache | Gain | Median time per token | Time to first token, median | Time to first token, p99 |
|---|---|---|---|---|---|---|
| 256 | 3,888 | 4,051 | +4% | 15 ms | 0.4 s | 2.7 s |
| 512 | 4,293 | 4,484 | +4% | 24 ms | 2.3 s | 5.4 s |

Latency columns are with the FP8 KV cache.

- **4,484 tokens/s per GPU is the highest Qwen3 number we have**: TP=4, CUDA graphs, FP8 KV cache, 512 requests at once.
- **The FP8 KV cache gain is now confirmed**: +4% at both loads, ahead in all 6 paired repeats. At 256 it has now gained in three separate jobs (+4.5%, +3.7% together with the larger prefill budget, +4.2%).
- **Going from 256 to 512 requests at once adds 10%** and costs latency: the median wait for the first token goes from 0.4 s to 2.3 s and the time per token from 15 ms to 24 ms.
- The 512 point is still the noisiest: its three repeats span 9% without the FP8 KV cache (4,093 to 4,479) and 6% with it. At 256 they span 3%.

Mixtral-8x7B (job 4108485):

| Requests at once | CUDA graphs | + FP8 KV cache | Gain | Median time per token | Time to first token, median | Time to first token, p99 |
|---|---|---|---|---|---|---|
| 256 | 2,353 | 2,424 | +3% | 25 ms | 0.8 s | 5.6 s |
| 512 | 2,769 | 2,843 | +3% | 42 ms | 1.3 s | 11.4 s |

- **2,843 tokens/s per GPU is the highest Mixtral number**, with the same setting as Qwen3's best.
- **The +3% is real**: ahead in all 6 paired repeats, and the repeats agree within 2%. Earlier it was inside the noise.
- 512 requests at once adds 18% over 256 and doubles the p99 wait for the first token.

## Attention backends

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
- The losses at 32 come from a slow first repeat (581 and 601 against 718 and 724 in the second), see the note on first repeats below. The second repeats are within 2% of the default.

gpt-oss-120b offers only FlashAttention and Triton in this container; not tested.

## Larger model: gpt-oss-120b

`openai/gpt-oss-120b` has about 117 billion parameters, four times Qwen3, and ships with 4-bit (MXFP4) weights. Like Qwen3 it is fine-grained: 128 experts, 4 active per token. It loads with TP=4, so it does not hit the slicing problem of Qwen3's quantised checkpoints. Real-text prompts, jobs 4107379 (settings) and 4108483 (batching), no failed requests.

![Tokens/s per GPU for gpt-oss-120b without optimisations and with CUDA graphs](img/serve_gptoss.svg)

| Setting | 32 at once | 256 at once | vs CUDA graphs at 256 | Repeats at 256 |
|---|---|---|---|---|
| Unoptimised | 151 | 1,052 | – | 1,011 and 1,092 |
| CUDA graphs | 978 | 2,656 | – | 2,750 and 2,561 |
| CUDA graphs + EP | 671 | 2,307 | −13% | 2,081 and 2,533 |
| CUDA graphs + FP8 KV cache | 545 | 2,510 | −5% | 2,548 and 2,473 |

Batching, TP=4 with CUDA graphs (also in the batching chart above):

| Requests at once | Tokens/s per GPU | Median time per token | Time to first token, p99 |
|---|---|---|---|
| 32 | 591 | 7 ms | 6.6 s |
| 64 | 948 | 13 ms | 3.9 s |
| 128 | 1,659 | 16 ms | 3.5 s |
| 256 | 2,570 | 21 ms | 4.6 s |
| 512 | 3,652 | 32 ms | 6.2 s |
| 1,024 | 3,752 | 56 ms | 13.6 s |

- **Peak: 3,752 tokens/s per GPU at 1,024 requests at once**, 84% of Qwen3's best with a model four times the size, and above Mixtral's best (2,843).
- **Throughput follows the parameters used per token, not the model size.** Per token, Qwen3 uses about 3 billion parameters, gpt-oss-120b about 5 billion and Mixtral about 13 billion; their best numbers are 4,484, 3,752 and 2,843.
- **CUDA graphs give 2.5× at 256 requests at once**, close to Qwen3's 3.4× and above Mixtral's 1.5×.
- **gpt-oss-120b keeps gaining up to 512 requests at once** (+42% over 256, against +10% for Qwen3 and +18% for Mixtral), then levels off (+3% at 1,024).
- **EP and the FP8 KV cache do not help, but neither loss is firm.** This model's repeats differ far more than the other two: the reference at 256 ranges from 2,514 to 2,750 over four runs, and one EP repeat (2,533) lies inside that range.
- **The numbers at 32 requests at once are not usable.** The same setting gave 803 and 1,152 in one job and 573 and 609 in the other.

### First repeats are slower

Across all real-text jobs the first repeat at 32 requests at once is the slower one in 27 of 37 pairs: by 6% on average for Mixtral, 5% for gpt-oss-120b and 2% for Qwen3, and up to 30% in the worst case. At 256 the first repeat is slower in 5 of 41 pairs. It is the first benchmark after a server starts, and it warms up with only 32 requests.

The cause is not kernel compilation: the compile warnings in the server logs are stamped during the warm-up wave, before measurement starts. Aligning the per-GPU power logs with the benchmark shows the slow repeats losing 1.3 to 3 s to a stall with all four GPUs idle, right after the warm-up wave; the server log is silent during it. For gpt-oss-120b such stalls are not limited to the first repeat: all four GPUs are idle for 16–41% of the measured time at every load except 512 requests at once, which is why its numbers are noisy. Conclusions in this document rest on the 256 and 512 points.

## Unoptimised and best numbers

The unoptimised server (eager, TP=4), the same server with CUDA graphs, and the combination CUDA graphs + FP8 KV cache + prefill budget 32,768, all three in one job per model (4101746 for Qwen3, 4101748 for Mixtral). Real-text prompts.

![Generated tokens/s per GPU without optimisations and with the best combination](img/serve_best.svg)

| Model | Requests at once | Unoptimised | CUDA graphs | Combination | Combination vs unoptimised | Combination vs CUDA graphs |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | 32 | 158 | 1,174 | 1,156 | 7.3× | −1% |
| Qwen3-30B-A3B | 256 | 1,160 | 3,886 | 4,030 | 3.5× | +4% |
| Mixtral-8x7B | 32 | 214 | 726 | 669 | 3.1× | −8% |
| Mixtral-8x7B | 256 | 1,561 | 2,368 | 2,446 | 1.6× | +3% |

- **At 256 requests at once the combination reaches 4,030 tokens/s per GPU for Qwen3 and 2,446 for Mixtral**, 3.5× and 1.6× the unoptimised server.
- **The highest numbers overall**, each model at its best load (see Peak throughput and Larger model):

| Model | Best tokens/s per GPU | Setting | Unoptimised at the same load | Gain |
|---|---|---|---|---|
| Qwen3-30B-A3B | 4,484 | CUDA graphs + FP8 KV cache, 512 requests at once | 2,410 | 1.9× |
| gpt-oss-120b | 3,752 | CUDA graphs, 1,024 requests at once | not measured (1,052 at 256) | – |
| Mixtral-8x7B | 2,843 | CUDA graphs + FP8 KV cache, 512 requests at once | 2,364 | 1.2× |

![Unoptimised server against the best setting, both at 512 requests at once](img/serve_peak_ratio.svg)

- **At the peak load the optimisations are worth much less than at 256.** The unoptimised server also gains from the extra requests: from 1,160 to 2,410 for Qwen3 (2.1×) and from 1,561 to 2,364 for Mixtral (1.5×), while the optimised one gains 11% and 17% (4,051 to 4,484 and 2,424 to 2,843, job 4108481 and 4108485). So the gain falls from 3.5× to 1.9× for Qwen3 and from 1.6× to 1.2× for Mixtral. Unoptimised Mixtral at 512 is as fast as Mixtral with CUDA graphs at 256 (2,368). CUDA graphs remove a fixed cost per step, and with more requests per step that cost is spread over more tokens.
- The unoptimised numbers at 512 come from jobs 4113255 and 4113256 (2 repeats each: 2,390 and 2,431 for Qwen3, 2,378 and 2,349 for Mixtral); the best ones from 4108481 and 4108485 (3 repeats). Different jobs on different nodes, so a few percent either way is noise.
- In the first Mixtral repeat 14 of 1,024 requests failed with "Server disconnected" at the client; the server log shows no error. The throughput counts only completed requests, so it is about 1% low. Earlier runs at 512 and 1,024 requests at once had no failures.
- **CUDA graphs carry almost all of it.** The other two settings together add 3–4% at 256 requests at once; at 32 they add nothing on Qwen3 and cost 8% on Mixtral.
- **The settings do not add up.** On Qwen3 the FP8 KV cache alone gave +4.5% (4,068, job 4088844) and with the larger budget +3.7%. On Mixtral it gave +2.8% alone and +3.3% combined. The differences are inside the noise.
- **The larger budget costs latency for no throughput**: the median wait for the first token at 256 rises from 0.5 s to 1.4 s on Qwen3 and from 0.8 s to 2.4 s on Mixtral. The setting we recommend is CUDA graphs + FP8 KV cache with the default budget.
- The unoptimised numbers on real text are slightly below those on random-token prompts (1,160 against 1,341 for Qwen3, 1,561 against 1,588 for Mixtral, different jobs).
- FP8 weights with the FP8 KV cache (EP) were not run.

## Dead ends kept in the logs

- Job 4083698 failed in 19 s: a non-executable `env` file in `~/.local/bin` shadowed the real one; the script now calls `/usr/bin/env`.
- Job 4084308: the benchmark client needs pandas for its own prompt files and the container has none; it is now installed to scratch and checked before any server starts.
- Job 4088248: FP8 and INT4 weights do not load with TP=4 (see Precision).
- The first serving number in `docs/results.md` (1,922 tokens/s per GPU) had no warm-up and 512 requests at once, so it is not comparable with the numbers here.

## Next steps

1. gpt-oss-120b again with 3 repeats and a longer warm-up, at 256 and 512 requests at once, to settle EP and the FP8 KV cache for this model.
2. Why EP is slower: vLLM can log how evenly the expert load is spread and can rebalance experts between GPUs (`--enable-eplb`); not tried yet.
3. FP8 weights at TP=2 or TP=1, where the slices stay a multiple of 128, together with Alexandros's GPUs-per-copy runs.
4. Serving section of `report.md`.

Raw logs are in `results/logs` (`serve-<job>_<i>.out` per point, `vllm-server-<job>_<setting>.log`, `gpu-<job>_<setting>.csv`), all serving runs in `results/serve.csv`.
