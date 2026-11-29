# Track A Proposal: MoE Expert Granularity vs. Interconnect on GH200

**Track:** Track A — Throughput (Training & Serving on GH200)

## Contributors

| Name | Clariden Account | GitHub |
|---|---|---|
| Christophe Hatoum | `course_00651` | `@Chrishatoum` |
| Darius Foodeei | `course_00628` | `@userdarius` |
| Alexandros Pantalos | `course_XXXXX` [TODO] | `@Alexp34` |
| Theo Le Fur | `course_XXXXX` [TODO] | `@0xtlf` |

## Objective

Maximize training throughput (Megatron-LM, tokens/s/GPU over 5 post-warmup steps) and serving throughput (vLLM, steady-state generated tokens/s/GPU and TTFT/TPOT/ITL percentiles) on Clariden GH200 nodes (4 GPUs/node, NVLink intra-node, Slingshot-11 inter-node).

As a unifying question, we study **how fine Mixture-of-Experts (MoE) experts can get before expert-parallel (EP) all-to-all communication dominates throughput**. Under the DeepSeek-V4 roofline rule, communication hides behind compute when expert width $d \ge d^* = C/(2B)$ (achieved compute $C$, all-to-all bandwidth $B$). We measure $B$ across 1–8 nodes, predict $d^*$, verify the cliff empirically, and measure how much each lever recovers.

## Plan

1. **Interconnect:** Measure NCCL `all_to_all` bandwidth on 1, 2, 4, and 8 nodes (4–32 GPUs) to parameterize `theory/roofline.py`.
2. **Training (Megatron-LM, mock data, 15 steps):**
   - Sweep a fixed-compute model family (16 layers, $h=2048$, `seq=4096`, constant active FFN width $k\cdot d = 8192$ and expert params $E\cdot d = 65536$): `dense` plus `g1`–`g16` (8–128 experts, top-1 to top-16, $d=8192\to 512$) on 1–8 nodes (`EP = GPUs`).
   - Report unoptimised baseline, each lever in isolation (`grouped_gemm`, permute `fusion`, `overlap_a2a` + delayed `wgrad`, blockwise `fp8`, distributed optimizer + comm overlap, selective `recompute`, node-group-limited routing, intra-node `deepep`), and the best combination.
   - **Headline large model:** Scale to a ~40B MoE (24 layers, $h=4096$, 64 experts, top-8, $d=2048$, ~6.4B active) on 4 and 8 nodes with baseline, per-lever ablations, and peak throughput.
3. **Serving (vLLM, 4× GH200):**
   - Benchmark released MoEs spanning fine-grained (`Qwen/Qwen3-30B-A3B`, `Qwen3-30B-A3B-FP8`), coarse (`mistralai/Mixtral-8x7B-v0.1`), and large MXFP4 (`openai/gpt-oss-120b`).
   - Ablate CUDA graphs, TP vs. EP, FP8 KV cache, prefix caching, and quantised weights in isolation and combined, across steady-state and prefix-heavy workloads.
4. **Deliverables:** Commit all scripts, configs, logs, and CSVs continuously; submit `report.md` by Sun 20 Dec.

## Compute Estimate

| Workload | Jobs | Scale | GPU-hrs |
|---|---:|---|---:|
| NCCL all-to-all (1–8 nodes) | 4 | 4–32 GPUs (~2 min) | 1 |
| Granularity & single-lever training sweeps | ~160 | 4–32 GPUs (~2.5 min) | 95 |
| Best combos & 40B headline training | ~25 | 16–32 GPUs (~4 min) | 45 |
| vLLM serving sweeps (4 released models) | ~20 | 4 GPUs (~15 min) | 20 |
| Setup, debugging & reruns (~25% buffer) | – | – | 40 |
| **Total** | **~210** | **4–32 GPUs** | **~200 (~50 node-hrs)** |
