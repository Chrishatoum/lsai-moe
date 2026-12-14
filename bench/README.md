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

h = 2048, 16 layers, seq 4096. Active FFN compute and total expert parameters are identical across g*, so only granularity changes. EP must divide the expert count (g1 runs at most EP=8). `LAYERS=4` gives a smaller model for single-GPU (EP=1, no-communication) controls.

| LEVER | What it tests |
|---|---|
| baseline | NCCL all-to-all, sequential experts, BF16 |
| grouped_gemm | one batched GEMM for all local experts |
| fusion | fused permute/unpermute and router kernels |
| overlap_a2a | hide EP all-to-all behind compute (sets CUDA_DEVICE_MAX_CONNECTIONS=32) |
| fp8 | FP8 blockwise training via Transformer Engine |
| distopt | distributed optimizer, grad-reduce and param-gather overlap |
| recompute | selective activation recomputation |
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
