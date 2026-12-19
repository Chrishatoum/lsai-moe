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

## Results

Full write-up, methodology and all figures: [`report.md`](report.md). Headline findings below.

All-to-all bandwidth per GPU (256 MB messages):

| Nodes | GPUs | Bandwidth |
|---|---|---|
| 1 | 4 | 262 GB/s |
| 2 | 8 | 40 GB/s |
| 4 | 16 | 24.3 GB/s |
| 8 | 32 | 18.2 GB/s |

**Fine experts lose disproportionately more across nodes.** With `grouped_gemm` isolating GEMM efficiency, going from 1 to 8 nodes costs g4 51%, g8 69% and g16 77% of its throughput — matching the predicted communication cliff `d* = C/(2·B)` once achieved compute is accounted for.

**Stock Megatron levers barely help at the finest granularity.** The best combination of `overlap_a2a` and `fusion` on top of `grouped_gemm` still leaves g16 at only 24% of its 1-node speed on 8 nodes.

**A two-stage (NVLink-then-Slingshot) token exchange fixes most of that.** `proto/hier_a2a` sends each token at most once per remote node instead of once per expert, deduplicating experts that share a node. Combined with group-limited routing, it takes g16 on 8 nodes from 4,136 to **12,623 tok/s/GPU — a 3.05× speedup, 72% of its 1-node speed** (vs 24% for the best stock combination).

**The same technique scales to realistic model sizes.** A 40.5B-total / 6.4B-active MoE reaches **2.39×** over its stock baseline on 8 nodes (96.5% weak-scaling efficiency from 4 to 8 nodes); a 115.8B / 5.1B model matching gpt-oss-120B's architecture reaches **1.59×**.

**Serving (single node, 4× GH200):** native FP8 weights gave Qwen3-30B-A3B a 47% throughput gain over BF16 at TP1, mostly from extra KV-cache headroom. EAGLE-3 speculative decoding helped at low concurrency (+27% at 8 requests) but lost to ordinary decoding at higher load (−56% at 128) until CUDA graphs were extended to cover more concurrent requests, which recovered most of the gap.

Full tables: `results/train.csv`, `results/serve.csv`. Status page: `docs/results.md` (charts in `docs/results.html`).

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
