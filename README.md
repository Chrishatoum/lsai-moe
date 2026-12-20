# MoE expert granularity vs. network on GH200

**How fine can Mixture-of-Experts experts get before expert-parallel communication dominates training throughput?**

ETH Zürich · Large-Scale AI Engineering · Autumn 2026 · Track A (training and serving throughput)
Christophe Hatoum, Darius Foodeei, Alexandros Pantalos, Theo Le Fur

📄 **[Full report](report.md)** · 📊 [Training results](docs/results.md) · 🚀 [Serving results](docs/serving.md) · 💡 [Plain-language explainer](docs/explainer.md)

---

## TL;DR

- **Finer experts hit a network wall.** Going from 1 to 8 nodes costs g4 51%, g8 69% and g16 77% of their per-GPU training throughput, consistent with a simple compute-vs-bandwidth model.
- **Stock Megatron optimisations don't fix it.** The best combination still leaves g16 at 24% of its single-node speed on 8 nodes.
- **A two-stage token exchange does.** Sending each token once per remote node (Slingshot), then fanning out inside the node (NVLink), combined with group-limited routing, gives g16 a **3.05× speedup on 8 nodes**, which recovers **72%** of its single-node speed.
- **It holds at realistic scale:** **2.39×** on a 40.5B-parameter MoE (96.5% weak-scaling efficiency from 4 to 8 nodes) and **1.59×** on a 115.8B model with gpt-oss-120B's architecture.

![Flat exchange vs best stock levers vs two-stage exchange on 2, 4 and 8 nodes](docs/img/hier_a2a.svg)

## The question

Fine-grained experts (many small experts, more of them per token) improve model quality at fixed compute. The catch is that every token is copied to each of its experts. Splitting experts N times finer keeps compute per token constant but multiplies network traffic by N. GPUs inside a node talk over NVLink, while GPUs on different nodes talk over Slingshot, which is several times slower. At some expert size, the GPUs start waiting on the network.

Following the DeepSeek-V4 analysis, each token-expert pair costs `6·h·d` FLOPs and `3·h` bytes, so communication stays hidden while

```
expert width  d  ≥  d* = C / (2·B)
```

where `C` is the achieved compute per GPU and `B` is the all-to-all bandwidth per GPU. We measure `B`, predict `d*`, check the prediction against training runs, and test which optimisations move the cliff.

## Setup

| | |
|---|---|
| Cluster | CSCS Clariden (Alps), NVIDIA GH200, 4 GPUs per node, 1–8 nodes |
| Training | Megatron-LM `core_v0.14.0` in NGC PyTorch 25.06 |
| Serving | vLLM in NGC vLLM 26.08 |

The granularity family shares hidden size 2048, 16 layers and sequence length 4096. Compute per token and total expert parameters are identical across `g1`–`g16`. Only the expert granularity changes.

| Model | Experts | Experts per token | Expert width |
|---|---:|---:|---:|
| dense | – | – | FFN 8192 |
| g1 | 8 | 1 | 8192 |
| g2 | 16 | 2 | 4096 |
| g4 | 32 | 4 | 2048 |
| g8 | 64 | 8 | 1024 |
| g16 | 128 | 16 | 512 |

## Results

### 1. The network falls off a cliff past one node

Measured all-to-all bandwidth per GPU (256 MB messages):

| Nodes | GPUs | Bandwidth | Predicted `d*` at 300 TFLOP/s |
|---:|---:|---:|---:|
| 1 | 4 | 262 GB/s | 571 |
| 2 | 8 | 40.2 GB/s | 3,731 |
| 4 | 16 | 24.3 GB/s | 6,173 |
| 8 | 32 | 18.2 GB/s | 8,242 |

### 2. Fine experts pay the most

With grouped GEMM controlling for GPU efficiency, training throughput in tokens/s/GPU:

| Model | 1 node | 2 nodes | 4 nodes | 8 nodes | Loss, 1 → 8 nodes |
|---|---:|---:|---:|---:|---:|
| g4 | 23,437 | 19,021 | 14,228 | 11,520 | −51% |
| g8 | 21,605 | 12,669 | 8,888 | 6,744 | −69% |
| g16 | 17,610 | 7,619 | 4,665 | 4,136 | −77% |

The predicted ordering holds. On 2 nodes the cliff sits between g2 and g4, exactly where `d*` puts it. The predicted magnitude is pessimistic because the MoE runs reach 135–200 TFLOP/s rather than the assumed 300.

### 3. Stock optimisations barely move it

Communication overlap (`overlap_a2a`) is the only stock lever that clearly helps across nodes. FP8, the distributed optimizer, recompute and group-limited routing give no consistent gain on the flat exchange. Stacking the best of them leaves g16 on 8 nodes at **4,273 tok/s/GPU, 24% of its single-node speed**.

### 4. A two-stage exchange recovers most of it

[`proto/hier_a2a`](proto/hier_a2a) replaces Megatron's token dispatcher at run time without patching the checkout. Each token crosses Slingshot at most once per remote node, and the receiving node copies it to its own GPUs over NVLink. Outputs and gradients match the stock exchange to rounding error (relative 1e-7 in FP32) on 2, 4 and 8 nodes.

| Nodes | Model | Flat exchange | Two-stage + group-limited routing | Speedup | Share of 1-node speed |
|---:|---|---:|---:|---:|---:|
| 2 | g16 | 7,619 | 14,811 | 1.94× | 84% |
| 4 | g16 | 4,665 | 12,914 | 2.77× | 73% |
| 8 | g8 | 6,744 | 14,676 | 2.18× | 68% |
| 8 | g16 | 4,136 | **12,623** | **3.05×** | **72%** |

The two levers compound. Group-limited routing does almost nothing on the flat exchange, but paired with deduplication it removes nearly all Slingshot traffic. In terms of the model, the two-stage exchange raises the effective bandwidth `B` rather than compute `C`. That is why it pays off most where tokens send the most duplicate copies: fine granularity, many nodes.

### 5. It scales to realistic models

| Model | Total / active params | Nodes | Best config | tok/s/GPU | TFLOP/s/GPU | Speedup |
|---|---|---:|---|---:|---:|---:|
| `big` | 40.5B / 6.4B | 8 | two-stage FP8 + group-limited routing | 5,569 | 233.2 | 2.39× vs baseline |
| `gptoss120b` | 115.8B / 5.1B | 8 | two-stage BF16 + group-limited routing | 5,169 | 162.4 | 1.59× vs flat |

### 6. Serving (single node, 4× GH200)

- **Native FP8 weights** gave Qwen3-30B-A3B a **47% throughput gain** over BF16 on one GPU, mostly from the extra KV-cache headroom.
- **EAGLE-3 speculative decoding** helped at low concurrency (+27% at 8 requests) but lost 56% at 128 requests. The cause was CUDA graph coverage: extending the graphs to 1,008 positions recovered most of the gap.
- **Prefix caching** raised throughput by 29% (Qwen3) and 39% (Mixtral-8x7B) when prompts share a prefix.
- **One four-GPU copy beat four single-GPU replicas** by about 33%, even with the best routing policy.

## Repository

| Path | Contents |
|---|---|
| [`report.md`](report.md) | Final report: methodology, all results, limitations, contributions |
| [`proposal.md`](proposal.md) | Original project proposal |
| [`env/`](env) | Container definitions and `setup.sh` (imports containers, clones Megatron-LM) |
| [`bench/`](bench) | Benchmark harness ([usage](bench/README.md)) |
| [`bench/train/`](bench/train) | Model definitions, optimisation flags, Megatron job script |
| [`bench/serve/`](bench/serve) | vLLM job script |
| [`bench/nccl/`](bench/nccl) | All-to-all bandwidth benchmark |
| [`theory/`](theory) | Predicted communication cliff from measured bandwidth |
| [`proto/hier_a2a/`](proto/hier_a2a) | Two-stage (NVLink, then Slingshot) all-to-all dispatcher |
| [`exp/iso_wallclock/`](exp/iso_wallclock) | Iso-wallclock granularity experiment on FineWeb-Edu |
| [`results/`](results) | Raw job logs and parsed CSVs ([`train.csv`](results/train.csv), [`serve.csv`](results/serve.csv)) |
| [`docs/`](docs) | Explainer, training results page, serving write-up, figures |

## Reproduce

Requires access to a Slurm cluster with GH200 nodes (scripts target CSCS Clariden).

```bash
./env/setup.sh                                                   # once: containers + Megatron-LM

for n in 1 2 4 8; do sbatch -N $n bench/nccl/a2a.sbatch; done    # measure all-to-all bandwidth
python3 theory/roofline.py 300                                   # predicted cliff at 300 TFLOP/s per GPU

bench/sweep.sh baseline 1 2 4 8                                  # all models × node counts
bench/submit.sh train g16 fp8 4                                  # one model, one optimisation, 4 nodes
bench/submit.sh serve Qwen/Qwen3-30B-A3B cudagraph               # serving with one optimisation

python3 bench/parse.py                                           # logs → results/train.csv, results/serve.csv
python3 bench/plot.py                                            # results/train.csv → docs/img/*.svg
```

**Training optimisations** (comma-separated to combine): `grouped_gemm`, `fusion`, `overlap_a2a`, `overlap_a2a_nodw`, `fp8`, `distopt`, `recompute`, `recompute_moe`, `deepep`, `grouplimit`
**Serving optimisations:** `cudagraph`, `ep`, `fp8kv`, `prefix`

## Team

| | Main contributions |
|---|---|
| **Christophe Hatoum** | Cluster environment, bandwidth benchmark, training and serving harness, granularity model family, `d*` communication model, baselines |
| **Darius Foodeei** | Lever sweeps, two-stage dispatcher, large-model runs, iso-wallclock campaign, training results page |
| **Alexandros Pantalos** | Serving workload benchmarks: FP8, prefix caching, replica routing, latency targets, EAGLE-3 and CUDA graph analysis |
| **Theo Le Fur** | Serving experiments on GH200 |

Full breakdown in [report §7](report.md#7-contributions).

## Acknowledgements

Compute provided by the Swiss National Supercomputing Centre (CSCS) on the Alps Clariden cluster.
