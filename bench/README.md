# Benchmarks

Every run writes `results/logs/<kind>-<jobid>.out` with a `BENCH ...` header. `python bench/parse.py` collects them into `results/train.csv` and `results/serve.csv`.

## Training (Megatron-LM, mock data, 15 iters, metric = mean of last 5)

```bash
bench/submit.sh train MODEL LEVER NODES [EP]
bench/submit.sh train g4 baseline 1
bench/submit.sh train g4 grouped_gemm,fusion,fp8 2
```

| MODEL | experts | top-k | expert width d |
|---|---|---|---|
| dense | - | - | ffn 8192 (same active compute) |
| g1 | 8 | 1 | 8192 |
| g2 | 16 | 2 | 4096 |
| g4 | 32 | 4 | 2048 |
| g8 | 64 | 8 | 1024 |
| g16 | 128 | 16 | 512 |
| big | 64 | 8 | 2048 (headline: ~40B total, ~6.4B active) |
| gptoss120b | 128 | 4 | 2880 (gpt-oss-120b geometry: ~116B total, ~5.1B active) |

h = 2048, 16 layers, seq 4096. Active FFN compute and total expert parameters are identical across g*, so only granularity changes. EP must divide the expert count (g1 runs at most EP=8). `LAYERS=4` gives a smaller model for single-GPU (EP=1, no-communication) controls.

| LEVER | What it tests |
|---|---|
| baseline | NCCL all-to-all, sequential experts, BF16 |
| grouped_gemm | one batched GEMM for all local experts |
| fusion | fused permute/unpermute and router kernels |
| overlap_a2a | hide EP all-to-all behind compute (sets CUDA_DEVICE_MAX_CONNECTIONS=32) |
| overlap_a2a_nodw | overlap_a2a without delayed wgrad (needed until TE >= 2.7) |
| fp8 | FP8 blockwise training via Transformer Engine |
| distopt | distributed optimizer, grad-reduce and param-gather overlap |
| recompute | selective activation recomputation |
| recompute_moe | selective recomputation of core_attn, moe_act and layernorm |
| deepep | DeepEP dispatcher (needs DeepEP installed; inter-node unlikely on Slingshot) |
| grouplimit | each token routed to at most GTOPK of NGROUPS node groups |

Combine levers with commas. Report each lever alone against baseline, then the best combination.

Whole grid in one go: `bench/sweep.sh baseline 1 2 4 8` (skips combinations with fewer experts than GPUs).

## Serving (vLLM, `vllm bench serve`)

```bash
bench/submit.sh serve HF_MODEL LEVER [GPUS]
bench/submit.sh serve Qwen/Qwen3-30B-A3B baseline
bench/submit.sh serve Qwen/Qwen3-30B-A3B cudagraph,ep
```

| LEVER | What it tests |
|---|---|
| baseline | TP across GPUs, eager mode, no prefix caching |
| cudagraph | CUDA graphs on |
| ep | expert parallelism instead of TP for MoE layers |
| fp8kv | FP8 KV cache |
| prefix | prefix caching on |

Workload via env: `IN`, `OUT`, `N`, `RATE` (default 1024/512/512/inf). FP8 or MXFP4 weights by choosing a released checkpoint, e.g. `Qwen/Qwen3-30B-A3B-FP8`, `openai/gpt-oss-120b`.

### Sweep: several lever sets in one job

```bash
bench/submit.sh sweep HF_MODEL ["LEVER LEVER ..."] [TIME]
SMOKE=1 bench/submit.sh sweep Qwen/Qwen3-30B-A3B "baseline ep"        # short check on debug, not parsed
NODES=2 bench/submit.sh sweep Qwen/Qwen3-30B-A3B "cudagraph,dp,ep" 00:40:00  # 8 engines over 2 nodes, EP all-to-all over Slingshot (dp levers only)
bench/submit.sh sweep g4 "cudagraph,uniform,gpu1 cudagraph,uniform,dp,ep"     # training granularity models g1..g16 (bench/serve/gmodel.py), random weights
sbatch bench/serve/download.sbatch Qwen/Qwen3-235B-A22B-FP8                     # large checkpoints (239 GB): download first, in a job
bench/submit.sh sweep Qwen/Qwen3-30B-A3B "" 00:45:00                  # baseline, ep, cudagraph, cudagraph,ep
bench/submit.sh sweep mistralai/Mixtral-8x7B-v0.1 "" 01:20:00
```

One allocation, one server start per lever set, then closed-loop load at each concurrency (`CONCS`, default `32 256`): `conc` requests warm up, then `WAVES`×`conc` requests are measured (default 2), repeated `REPS` times (default 2) with a different prompt seed. The same seeds are used for every lever set, so runs pair up. Each point is its own `results/logs/serve-<job>_<setting>_c<conc>_r<rep>.out`; a lever set whose server fails to start is recorded as failed and the job continues. Jobs go to the `preemptable` partition with `--requeue`: a preempted job restarts and skips the points it already finished.

`DATA=text` replaces the random-token prompts with `IN`-token chunks of War and Peace (downloaded once to scratch, cut by `bench/serve/prompts.py` with the model's tokenizer), since random tokens may not route to experts like real text. Each lever set also writes `results/logs/gpu-<job>_<lever>.csv` (timestamp, GPU, utilisation %, power W, memory MiB, once a second).

```bash
DATA=text bench/submit.sh sweep Qwen/Qwen3-30B-A3B "cudagraph cudagraph,ep" 00:25:00
```

Extra sweep levers, each meant to be combined with `cudagraph`:

| LEVER | What it tests |
|---|---|
| fp8w | released FP8 weights (Qwen3-30B-A3B: `Qwen/Qwen3-30B-A3B-FP8`), served under the base model's name |
| int4w | released INT4 weights (`RedHatAI/Qwen3-30B-A3B-quantized.w4a16`) |
| chunk`N` | chunked-prefill budget `--max-num-batched-tokens N` (vLLM default here: 8192) |
| attn`NAME` | attention kernel `--attention-backend NAME`: `attnflashinfer`, `attntriton_attn` (vLLM default here: `flash_attn`) |
| rr | with `ep`: `--expert-placement-strategy round_robin`. In vLLM 0.27.1 it falls back to contiguous blocks for models without expert groups (all three of ours), so it measures plain EP; use `placerr` |
| ebal | with `ep`: log vLLM's `balancedness` every 50 steps in the server log, experts never moved. As coded in 0.27.1 it is each GPU's mean load over the MoE layers divided by its load in its busiest layer, summed over GPUs: 1.0 only if every layer splits the tokens the same way |
| cg`N` | CUDA graphs captured up to batch `N` (`--max-cudagraph-capture-size`; default 512, larger batches run without graphs) |
| dp | one engine per GPU for attention (`--data-parallel-size 4 --tensor-parallel-size 1`) behind one port; the MoE layers stay shared: experts sliced as in TP, or placed whole with `ep`, tokens exchanged (all-gather + reduce-scatter) in every MoE layer. Not a full copy per GPU |
| gpu1 | one GPU only (TP=1), no communication; requests at once scaled to a quarter so the load per GPU matches |
| pbal | with `ep,ebal`: our plugin logs per-layer balancedness (`EPLB[fixed]` lines) and dumps per-layer, per-expert load to `results/logs/load-<job>_<lever>.jsonl` |
| place`NAME` | with `ep`: experts placed on GPUs from `results/placement/<model>-NAME.json` by our plugin (`placerr`: true round-robin; `placegreedy`: balanced on measured load) |
| fp8tp | FP8 weights under TP=4 through our plugin (block scales refined from 128 to 64, backported from vLLM main), with `--moe-backend triton` |
| uniform | router replaced by uniform random experts (`VLLM_MOE_ROUTING_SIMULATION_STRATEGY`): routing even on average (each step still random), throughput only, output is garbage |
| moecfg`NAME` | Triton MoE kernel settings from `results/moe_configs/NAME/` (`VLLM_TUNED_CONFIG_FOLDER`); vLLM 0.27.1 has none for GH200. `h200`: vLLM's H200 files renamed for GH200; `gh200`: tuned here (below). Recorded as failed if the server log does not show the file was used |
| eplb | with `ep`: expert load balancing, experts moved between GPUs every `EPLB_STEPS` steps (default 500), balancedness logged |

Tuning the MoE kernel settings on the GH200 (vLLM's `benchmark_moe.py` from v0.27.1 does the timing; our driver splits the settings over the 4 GPUs and saves after each one, so a preempted job resumes). Shapes are `E,N,H,TOPK` with N the expert width per GPU; raw timings go to `results/moe_tune/`, the fastest settings to `results/moe_configs/gh200/`:
```
SMOKE=1 sbatch --partition=debug --time=00:20:00 bench/serve/tune.sbatch "8,3584,4096,2"   # 4 settings x 2 batch sizes per GPU
sbatch --time=01:30:00 bench/serve/tune.sbatch "128,192,2048,8 8,3584,4096,2"               # Qwen3 and Mixtral at TP=4
sbatch --time=01:30:00 bench/serve/tune.sbatch "32,768,2048,8 2,14336,4096,2"               # Qwen3 and Mixtral at EP=4
```

Batching: set `CONCS`; above 256 the server gets `--max-num-seqs`. Above about 380 concurrent requests the 758 to 838 text prompts are reused within a run (prefix caching is off, so a repeat costs the same).

```bash
L="cudagraph cudagraph,fp8kv cudagraph,fp8w cudagraph,int4w cudagraph,chunk2048 cudagraph,chunk32768"
DATA=text bench/submit.sh sweep Qwen/Qwen3-30B-A3B "$L" 00:45:00
DATA=text CONCS="32 64 128 256 512 1024" bench/submit.sh sweep Qwen/Qwen3-30B-A3B cudagraph 00:25:00
DATA=text bench/submit.sh sweep Qwen/Qwen3-30B-A3B "cudagraph cudagraph,attnflashinfer cudagraph,attntriton_attn" 00:35:00
```

TP vs EP: with `ep` on one engine vLLM keeps attention tensor-parallel and gives each GPU whole experts (Qwen3-30B-A3B: 32 of 128, width 768; Mixtral-8x7B: 2 of 8, width 14336) instead of a quarter-width slice of every expert. Tokens are already on every GPU, so there is no all-to-all; the cost of EP is uneven load when routing is skewed.

Levers `pbal`, `place<NAME>` and `fp8tp` patch vLLM at run time through a plugin in `bench/serve/overlay/` (put on `PYTHONPATH`, enabled per lever with `MOE_PATCHES`); nothing in the container is changed. A lever whose patch does not report `MOE_PATCH applied` in the server log is recorded as failed. Greedy maps come from a load dump:

```bash
DATA=text bench/submit.sh sweep Qwen/Qwen3-30B-A3B cudagraph,ep,ebal,pbal 00:20:00
python3 bench/serve/make_placement.py results/logs/load-<job>_cudagraph+ep+ebal+pbal.jsonl --out results/placement/Qwen3-30B-A3B
DATA=text bench/submit.sh sweep Qwen/Qwen3-30B-A3B "cudagraph cudagraph,ep cudagraph,ep,placerr cudagraph,ep,placegreedy cudagraph,ep,eplb" 00:40:00
```

Serving results are written up in `docs/serving.md`. After `python3 bench/parse.py`, `python3 bench/plot_serve.py` redraws every chart in `docs/img/` from `results/serve.csv`; points not yet measured are drawn as dashed TBD boxes.

## Network

`for n in 1 2 4 8; do sbatch -N $n bench/nccl/a2a.sbatch; done` measures all-to-all bandwidth per node count.

On the login node use `python3`, not `python`: `python3 bench/parse.py`.

### Prefix caching on real-text prompts

On Clariden, run `bash env/setup.sh` once for the clone. From the repo root:

```bash
P=bench/serve/prefix
JOB=$(bash "$P/submit.sh" qwen smoke)
echo "$JOB"
squeue -u "$USER"
# After the array finishes
python3 "$P/report.py" "${JOB%%;*}" smoke
```

Repeat with `full` in both commands to collect measurements, and substitute
`mixtral` for `qwen` to run the second model. Each array runs four TP4 cases,
one at a time: distinct prefixes with cache off/on (indices 0/1) and a shared
768-token prefix with cache off/on (indices 2/3). Inputs are 1,024 tokens with
matched suffixes across workloads and identical requests within each cache pair.

Full runs use CUDA graphs, 512 output tokens, concurrency 256 and two seeded
repeats. Each repeat starts a fresh server and uses 256 separate warmup requests
before the 512 measured requests. Warmup primes the shared prefix. Smoke runs
use shorter outputs and one repeat. The report prints generated tokens/s/GPU
and p50/p99 time to first token averaged over repeats. Per-repeat measurements
are in `results/prefix-<array>.csv`. For missing or failed points inspect
`results/logs/prefix-<array>_<index>.log` and the corresponding server and client logs.

### Throughput at a latency target

From the project root, with the prefix benchmark's War and Peace corpus in scratch
and the vLLM environment configured, submit one four-GPU allocation per model:

```bash
mkdir -p results/logs
sbatch bench/serve/latency/run.sbatch qwen
sbatch bench/serve/latency/run.sbatch mixtral
```

Set `VLLM_ENV` at submission if the EDF has a different name. Each job uses
TP4 with CUDA graphs, prefix caching disabled, and distinct 1,024-token prompts
with 512-token outputs. For each seed, warm up on 32 separate prompts, then offer
4, 8, 16, 24, 32 and 40 requests/s with no client concurrency cap. Each rate gets
2,048 requests per repeat. Repeat two reverses the rate order on the same server.

A rate qualifies if **both repeats** complete all requests without failures,
p99 TTFT ≤1,000 ms, p99 TPOT ≤50 ms, and achieved requests/s ≥90% of the offered
rate (including drain). Among qualifying rates select the highest mean generated
tokens/s. A passing highest tested rate leaves the upper bound open. Per-repeat
latencies, achieved throughput, and pass flags are in `results/latency-JOB-a0.csv`.
The job prints its selection to `results/logs/latency-JOB.log`. Regenerate it
with `python3 -m bench.serve.latency.report JOB` (add `--attempt N` for a retry).

### GPUs per model copy (TP1/2/4)

From the project root, with the prefix experiment's corpus and EDF, run
`mkdir -p results/logs` and `sbatch bench/serve/tp/run.sbatch`. Set `VLLM_ENV`
at submission if using a named EDF. One four-GPU node allocation runs Qwen and
Mixtral serially. Each job step requests the active GPU count of its single vLLM copy.
TP1 and TP2 use exactly the prefix benchmark's full distinct/cache-off control:
two seeds, 256 warmups, and 512 requests of 1,024 input / 512 output tokens at
concurrency 256. TP4 uses the corresponding raw control logs (Qwen 4091735,
Mixtral 4091842, point 0). Keep those four .out files under `results/logs/`.

The job prints mean generated tokens/s per copy and per active GPU and writes
`results/tp-JOB-a0.csv` with both repeats. To regenerate, use
`python3 -m bench.serve.tp.report JOB`. If a configuration fails, the other
configurations still run. Check its .log and .server files for the cause before
attributing a missing measurement to model fit.

### Qwen3 FP8 weights per copy

With the same corpus, EDF and log directory, submit
`sbatch bench/serve/tp/fp8_tp1.sbatch` for TP1 and
`sbatch bench/serve/tp/fp8_tp2.sbatch` for TP2.
The released `Qwen/Qwen3-30B-A3B-FP8` checkpoint uses 128-wide blocks.
TP1 keeps the full 768-wide experts and TP2 splits each into two 384-wide
slices. Both widths are multiples of 128. Each job stages the checkpoint in the
shared Hugging Face cache before timing and reruns the BF16 control on the
same node. It uses the distinct workload above, the base tokenizer, CUDA
graphs, default KV precision and no expert parallelism or prefix caching.
Each arm gets a fresh server. Seed 1 runs BF16 then FP8 and seed 2 reverses
the order.

Regenerate `results/fp8-tpN-JOB-a0.csv` with
`python3 -m bench.serve.tp.fp8 N JOB` (add `--attempt A` for a retry).
The summary checks the engine settings, warmup, request counts and token
totals. It reports throughput per copy and active GPU, p50/p99 latency and
paired FP8/BF16 throughput ratios. A ratio above one favours FP8.

### Speculative decoding with EAGLE-3

Submit `sbatch bench/serve/spec/run.sbatch qwen` and
`sbatch bench/serve/spec/run.sbatch gptoss` from the project root with
`results/logs/` present. Each model gets a TP4 job using the existing real-text
corpus, CUDA graphs, greedy sampling and prefix caching off. Both arms allow
512 scheduled sequences. The speculative arm uses its released RedHatAI EAGLE-3
head and five draft tokens. Concurrency is 8, 32, 128, 256 and 512, with two
matched seeds per point, 1,024 input tokens and 512 output tokens. The summary
`results/spec-JOBID-a0.csv` reports generated tokens/s/GPU, the throughput ratio
and mean per-run median time per output token. A ratio above one favours EAGLE-3.
The first measured load without a gain is a grid point; inspect both repeats
in the raw client logs for near-ties. Server logs record startup failures.

### Does EAGLE-3 run out of CUDA graphs?

Run both halves from the project root with the same EDF and corpus as above.

```bash
sbatch --job-name=qwen-graph-a bench/serve/spec/run.sbatch qwen graph-a
sbatch --job-name=qwen-graph-b bench/serve/spec/run.sbatch qwen graph-b
```

Each job runs Qwen3 TP4 at 32, 64, 80, 96 and 128 concurrent requests with
ordinary decoding, EAGLE-3 with two or five drafts, and five drafts with
`--max-cudagraph-capture-size 1024`. Job A uses seed 1. Job B uses seed 2
and reverses both orders. Every point warms up with C requests and measures
2C, using the same 1,024-in/512-out greedy workload as the original sweep.

The vLLM 26.08 worker logs the target runner's actual CUDA graph dispatch
decision on rank zero to node-local storage. The client snapshots the file
at the same boundaries as vLLM's speculative metrics, excluding probes and
warmups. Each DISPATCH row records uniform decode (1/0), requests, tokens,
padded tokens, mode and step count. The CSV reports the fraction of uniform
decode steps dispatched as FULL or PIECEWISE. It excludes mixed/prefill steps
and measures dispatch, not hardware replay time. Verify effective graph sizes
in the server log (vLLM rounds to a multiple of the decode width).

Each job writes `results/spec-graph-{a,b}-JOBID-a0.csv`. Regenerate with
`python3 -m bench.serve.spec.graph_report spec-graph-a-JOBID-a0 1` (B uses 2).
Compare five drafts with default and extended capture within each seed.
If coverage recovers at 96 and 128 but throughput does not, graph fallback
alone cannot explain the slowdown.

### Prefix routing across replicas

From the repository root with the same EDF and corpus as the prefix experiment:

```bash
mkdir -p results/logs
for seed in 1 2; do sbatch --job-name="route-$seed" bench/serve/traffic/routing.sbatch "$seed"; done
```

Each seed compares Qwen3 TP4 with four independent TP1 servers on one GH200
node. Prefix caching is on, with 24 GiB of KV cache per GPU in both layouts.
The 512 prefixes of 768 tokens occupy 393,216 positions before suffixes and
outputs. This intentionally puts pressure on a single replica's cache.
Use the server logs for actual capacity. At most 256 requests are in flight
across the node. Each prompt ends in a distinct 256-token window of War and
Peace and generates 512 tokens greedily. The client sends exact token IDs.

For each seed and demand pattern, all policies see the same request sequence.
Uniform demand samples all keys equally. Hot demand sends 35% to key zero
and samples the others uniformly. Round-robin and fewest outstanding requests
ignore keys. Hash routes key k to server k mod 4. Bounded routing keeps this
assignment unless the home has at least eight more outstanding requests than
the least busy replica. TP4 has a single shared cache. Seed 2 reverses the
order of the layouts and the points within each layout.

A fresh cache salt per point prevents reuse from preceding workloads. Warm
768 requests, drain, then measure 1,536 more. The non-streaming client checks
the returned token counts. Server TTFT includes queue plus prefill. TPOT is
the server's mean gap per request. Throughput includes client overhead and
drain, divided by four GPUs. Cache hit percentage counts reused prompt tokens.
Full-prefix percentage counts requests reusing at least 768 tokens. Imbalance
is peak over mean replica request count or time-integrated in-flight load.
These timings are distinct from the client-side streaming experiment.

The server logs and per-request records are in `results/logs/routing-*`.
Rebuild a job CSV with `python3 -m bench.serve.traffic.routing routing-JOB-a0 SEED report`.
Compare policies within the same seed and pattern. Check hit rates and load
imbalance alongside throughput and p99 latency.

### Mixed prompt lengths and streaming interference

```bash
mkdir -p results/logs
for seed in 1 2; do sbatch --job-name="mixed-$seed" bench/serve/traffic/mixed.sbatch "$seed"; done
```

Each Qwen3 TP4 job starts a fresh server for each chunked prefill budget
(2,048, 8,192 and 32,768 total scheduled tokens per step). Prefix caching is
off. The client generates a trace of 800 arrivals with exponentially spaced
gaps rescaled to 12 requests/s. At 0%, 5%, 10% and 25% long prompts, the same
arrivals are replayed without waiting for earlier requests. Short inputs
contain 256 tokens. For nested subsets of arrivals, extend the same text to
16,384 tokens. All responses generate exactly 128 tokens. Each point warms
up separately on 32 short and 4 long requests. Seed 2 reverses both orders.

The primary comparison is short-request p99 inter-token latency (ITL) against
the all-short control at the same budget and seed. Also compare budgets at
fixed mix. Changing the mix changes total prefill work. Long-only tail
estimates are especially noisy at 5% (40 requests). ITL pools individual
client-observed token gaps within a class. TPOT averages gaps per request.
The p99 maximum gap uses each request's single longest pause. The client
validates every streamed token, records scheduling lag separately, and times
TTFT from dispatch. Throughput includes drain. At this fixed arrival rate it
measures delivered traffic, not peak capacity. The node totals are repeated
on both class rows. Do not add those columns together.

vLLM can deliver several token IDs in one streaming event even at a stream
interval of one. All tokens in that event share the client arrival time.
The raw `bundles` pairs give the zero-based first token index and bundle
size. The CSV counts the resulting zero-length gaps in `bundled_gaps`.
Compare `p99_itl_ms` with `p99_event_gap_ms`, which excludes gaps within
the same event. Older successful runs required one token per event.

Per-request gaps in microseconds and arrival times in seconds are in
`results/logs/mixed-*.jsonl.gz`. To verify arrival pairing and regenerate
the 21 class rows per seed, run
`python3 -m bench.serve.traffic.mixed mixed-JOB-a0 SEED report`.
Run the workload tests with Python 3.12 and aiohttp using
`python3 -m unittest bench.serve.traffic.test_routing bench.serve.traffic.test_mixed`.
