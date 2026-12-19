# MoE expert granularity vs. network on GH200

ETH Zürich, Large-Scale AI Engineering, Autumn 2026 — Track A (training and serving throughput).

**Question:** how fine can Mixture-of-Experts experts get before expert-parallel communication dominates training throughput?

Fine-grained experts (many small experts, more of them per token) improve model quality at fixed compute, but every token is copied to each of its experts. Splitting experts N times finer keeps compute per token constant while multiplying network traffic by N. Inside a node GPUs talk over NVLink; across nodes over Slingshot, which is several times slower. At some expert size the GPUs start waiting on the network.

Following the DeepSeek-V4 analysis, each token-expert pair costs `6·h·d` FLOPs and `3·h` bytes, so communication stays hidden while

```
expert width d  ≥  d* = C / (2·B)
```

with `C` the achieved compute per GPU and `B` the all-to-all bandwidth per GPU. We measure `B`, predict `d*`, then check the prediction against training runs and test which optimisations move it.

## Setup

- Cluster: CSCS Clariden (Alps), GH200, 4 GPUs per node
- Training: Megatron-LM `core_v0.14.0` in NGC PyTorch 25.06
- Serving: vLLM in NGC vLLM 26.08

Models (hidden 2048, 16 layers, sequence 4096). Compute per token and total expert parameters are identical across `g*`; only granularity changes.

| Model | Experts | Experts per token | Expert width |
|---|---|---|---|
| dense | – | – | FFN 8192 |
| g1 | 8 | 1 | 8192 |
| g2 | 16 | 2 | 4096 |
| g4 | 32 | 4 | 2048 |
| g8 | 64 | 8 | 1024 |
| g16 | 128 | 16 | 512 |

## Results so far

All-to-all bandwidth per GPU (256 MB messages):

| Nodes | GPUs | Bandwidth |
|---|---|---|
| 1 | 4 | 262 GB/s |
| 2 | 8 | 40 GB/s |
| 4 | 16 | 24.3 GB/s |
| 8 | 32 | 18.2 GB/s |

Training throughput, baseline (no optimisations), tokens/s/GPU:

| Model | 1 node | 2 nodes | 4 nodes | 8 nodes |
|---|---|---|---|---|
| dense | 41,374 | 39,453 | 27,925 | 34,149 |
| g1 | 22,228 | 27,045 | – | – |
| g2 | 21,080 | 23,024 | 21,351 | – |
| g4 | 15,843 | 16,379 | 15,122 | 11,519 |
| g8 | 10,504 | 12,585 | 8,844 | 6,618 |
| g16 | 6,122 | 7,237 | 4,225 | 3,995 |

Finer experts are slower even on one node (no grouped GEMM: experts run sequentially) and lose more across nodes.

Training throughput with `grouped_gemm`, tokens/s/GPU:

| Model | 1 node | 2 nodes | 4 nodes | 8 nodes |
|---|---|---|---|---|
| g1 | 25,959 | 25,489 | – | – |
| g2 | 24,877 | 22,640 | 21,556 | – |
| g4 | 23,437 | 17,460 | 14,880 | 11,026 |
| g8 | 21,605 | 12,554 | 8,708 | 7,187 |
| g16 | 17,610 | 7,645 | 4,720 | 4,166 |

Grouped GEMM speeds up one node by 1.2× (g1) to 2.9× (g16) but changes multi-node throughput by less than about 12%: there the network is the limit. From 1 to 2 nodes g1 loses 2%, g16 57%.

One optimisation at a time on top of `grouped_gemm` (single runs of 15 steps; 4- and 8-node runs are noisy):

| Lever | Effect vs `grouped_gemm` alone |
|---|---|
| `overlap_a2a` | faster in all 9 multi-node runs: +3% to +28% (g4 +20%, g8 +28% on 2 nodes); −5% to −20% on 1 node; crashes when each GPU holds one expert (g1 on 2 nodes, g2 on 4, g4 on 8) |
| `fusion` | +2% to +7% on 1 and 2 nodes, no clear effect on 4 and 8 |
| `fp8` | MoE slower on 1 node (−5% to −31%), no pattern across nodes; dense +8% on 1 node |
| `distopt`, `recompute`, `grouplimit` | no consistent gain |

Combined `grouped_gemm,fusion,overlap_a2a` on 2 nodes: g2 19,464, g4 21,460, g8 15,189, g16 8,946 (g4 +23% over `grouped_gemm` alone, 92% of its 1-node speed).

Serving, Qwen3-30B-A3B, 1 node, TP=4, baseline: 1,922 output tokens/s/GPU, median TTFT 3.3 s, median TPOT 50 ms.

Full tables: `results/train.csv`, `results/serve.csv`. Status page: `docs/results.md` (same content with charts in `docs/results.html`).

## Repository

| Path | Contents |
|---|---|
| `env/` | container definitions and `setup.sh` (imports containers, clones Megatron-LM) |
| `bench/` | benchmark harness, see [`bench/README.md`](bench/README.md) |
| `bench/train/` | model definitions, optimisation flags, Megatron job script |
| `bench/serve/` | vLLM job script |
| `bench/nccl/` | all-to-all bandwidth benchmark |
| `theory/` | predicted communication cliff from measured bandwidth (training and serving) |
| `exp/iso_wallclock/` | iso-wallclock granularity experiment |
| `proto/hier_a2a/` | hierarchical (NVLink then Slingshot) all-to-all dispatcher prototype |
| `results/` | raw job logs and parsed CSVs |
| `docs/` | plain-language explainer, training results page, serving write-up |
| `proposal.md` | Track A project proposal |
| `report.md` | final report |

## Reproduce

```bash
./env/setup.sh                                          # once: containers + Megatron-LM

for n in 1 2 4 8; do sbatch -N $n bench/nccl/a2a.sbatch; done   # network bandwidth
python3 theory/roofline.py 300                          # predicted cliff at 300 TFLOP/s per GPU

bench/sweep.sh baseline 1 2 4 8                         # all models x node counts
bench/submit.sh train g16 fp8 4                         # one model, one optimisation, 4 nodes
bench/submit.sh serve Qwen/Qwen3-30B-A3B cudagraph      # serving with one optimisation

python3 bench/parse.py                                  # logs -> results/train.csv, results/serve.csv
python3 bench/plot.py                                   # results/train.csv -> docs/img/*.svg (charts in docs/results.md)
```

Training optimisations: `grouped_gemm`, `fusion`, `overlap_a2a`, `overlap_a2a_nodw`, `fp8`, `distopt`, `recompute`, `recompute_moe`, `deepep`, `grouplimit` (comma-separated to combine). Serving: `cudagraph`, `ep`, `fp8kv`, `prefix`.
