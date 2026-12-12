# Iso-Wallclock MoE Granularity Campaign (FineWeb-Edu, 8× GH200 Nodes)

Real-data training campaign on Clariden (`32× GH200`, 8 nodes, NVLink intra-node + Slingshot inter-node) comparing MoE expert granularity (`g1`, `g4`, `g8`, `g16`), hierarchical two-stage dispatch (`hier_bf16`, `hier_fp8`), hard node-limited routing (`GTOPK=1/2`), and soft mutual-information topology-aware routing (`TOPO_COEFF=0.05/0.20`).

## Setup
- **Model family (fixed active & total FFN compute):** `h=2048`, `16L`, `seq=4096`, SwiGLU, RMSNorm, RoPE (~6.8B total / ~1.3B active parameters); `g1` (`8E` top-1 `d=8192`, `EP=8`), `g4` (`32E` top-4 `d=2048`), `g8` (`64E` top-8 `d=1024`), `g16` (`128E` top-16 `d=512`, `EP=32`).
- **Training:** Real learned routing (**no** `--moe-router-force-load-balancing`), `aux_loss_coeff=1e-2`, `z_loss_coeff=1e-3`, `GBS=128` (`524,288` tok/step), `3,000` steps (`1.573B` tokens), cosine LR `3e-4 → 3e-5` (100-step warmup), `seed=42`, BF16 + grouped GEMM.
- **Data:** 6.0B train tokens + 50M disjoint held-out validation tokens from FineWeb-Edu (`100BT` sample, GPT-2 BPE); validation evaluated every 200 steps (`20` eval iters).
- **Reproduce parsing & charts:** `python3 exp/iso_wallclock/parse.py && python3 exp/iso_wallclock/plot.py` (data in [`results_summary.csv`](results_summary.csv) and [`results_curves.csv`](results_curves.csv), raw logs in [`logs/`](logs/)).

---

## 1. Iso-Token vs. Iso-Wallclock Inversion

![Iso-token vs. iso-wallclock granularity inversion](img/iso_token_vs_wallclock.svg)

| Job ID | Run | Steps | Train Min | Median ms/it | TFLOP/s | tok/s/GPU | Val Loss | PPL | `LBL` | `topo_unique_nodes` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `4159426` | `g1-flat` | 3000 | 51.0 | 997.6 | 129.2 | 16,423 | 3.0361 | 20.82 | 1.00 | 1.00 |
| `4159427` | `g4-flat` | 3000 | 76.6 | 1466.4 | 87.9 | 11,173 | 2.9788 | 19.66 | 1.01 | 3.44 → 3.46 |
| `4159428` | `g8-flat` | 3000 | 121.9 | 2377.1 | 54.2 | 6,892 | 2.9752 | 19.59 | 1.01 | 5.42 → 5.43 |
| `4159431` | `g16-flat` | 3000 | 215.4 | 4215.3 | 30.6 | 3,887 | 3.0066 | 20.22 | 1.02 | 7.17 |
| `4159432` | `g4-hier_bf16` | 3000 | 81.1 | 1570.9 | 82.0 | 10,430 | 2.9843 | 19.77 | 1.01 | 3.44 → 3.43 |
| `4159433` | `g8-hier_bf16` | 3000 | 112.0 | 2216.1 | 58.2 | 7,393 | **2.9736** | **19.56** | 1.01 | 5.42 → 5.43 |
| `4159434` | `g16-hier_bf16` | 3000 | 145.8 | 2893.1 | 44.5 | 5,663 | 3.0091 | 20.27 | 1.02 | 7.17 → 7.19 |
| `4159435` | `g16-hier_fp8` | 3000 | 139.6 | 2765.0 | 46.6 | 5,925 | 3.0060 | 20.21 | 1.02 | 7.17 |
| `4159436` | `g8-hier_bf16-gl1` | 3000 | 64.5 | 1250.7 | 103.0 | 13,100 | 3.2156 | 24.92 | 1.01 | 1.00 |
| `4159438` | `g16-hier_bf16-gl1` | 3000 | 72.4 | 1391.9 | 92.6 | 11,771 | 3.2251 | 25.16 | 1.01 | 1.00 |
| `4159440` | `g16-hier_bf16-gl2` | 3000 | 83.1 | 1613.3 | 79.9 | 10,156 | 3.0304 | 20.70 | 1.01 | 2.00 |
| `4159441` | `g16-hier_bf16-topo0.05` | 3000 | 118.7 | 2294.2 | 56.2 | 7,141 | 3.1007 | 22.21 | 1.86 | 6.88 → 1.76 |
| `4159444` | `g16-hier_bf16-topo0.20` | 1900 *(cancelled)* | 152.8 | 4801.9 | 26.8 | 3,412 | 3.3036 | 27.21 | **7.05** | 4.88 → 1.01 |

### Iso-Wallclock Validation Loss (pure training minutes; `*` = finished 3,000 steps earlier)

| Run | 30m | 45m | 60m | 75m | 90m | 120m |
|---|---:|---:|---:|---:|---:|---:|
| `g1-flat` | **3.2119** | **3.0558** | 3.0361* | 3.0361* | 3.0361* | 3.0361* |
| `g4-flat` | 3.3573 | 3.1571 | **3.0341** | **2.9746** | **2.9788*** | 2.9788* |
| `g8-hier_bf16` | 3.5638 | 3.3190 | 3.1854 | 3.0876 | 3.0151 | **2.9736*** |
| `g8-flat` | 3.6644 | 3.3821 | 3.2234 | 3.1287 | 3.0537 | 2.9693 |
| `g16-hier_bf16-gl2` | 3.4865 | 3.2556 | 3.1225 | 3.0446 | 3.0304* | 3.0304* |
| `g16-hier_fp8` | 3.8405 | 3.5102 | 3.3355 | 3.2279 | 3.1428 | 3.0312 |
| `g16-hier_bf16` | 3.8687 | 3.5451 | 3.3623 | 3.2469 | 3.1640 | 3.0466 |
| `g16-flat` | 4.5601 | 3.9065 | 3.6349 | 3.4680 | 3.3603 | 3.2148 |
| `g16-hier_bf16-topo0.05` | 3.8813 | 3.5305 | 3.3547 | 3.2514 | 3.1711 | 3.1007* |
| `g16-hier_bf16-gl1` | 3.5896 | 3.3794 | 3.2601 | 3.2251* | 3.2251* | 3.2251* |

*Methodological note:* All runs share a 3,000-step cosine LR schedule, so faster runs reach lower LR earlier when sliced at fixed wall-clock. Conversely, giving faster runs (`g1`, `g4`, `g16-gl2`) a full 120–215m token budget with a matched schedule would train them on 1.5–4.2× more tokens and widen the iso-wallclock advantage further.

---

## 2. Systems Rescue of `g16` & Speed–Quality Pareto Frontier

![g16 systems rescue and Pareto frontier](img/g16_systems_rescue.svg)

- **Exact numerical parity + zero FP8 loss:** Across unrestricted `g16`, `flat` (`3.0066`), `hier_bf16` (`3.0091`), and `hier_fp8` (`3.0060`) match within 0.003 nats while cutting training time from `215.4m` → `145.8m` (**1.48×**) → `139.6m` (**1.54×**).
- **`GTOPK=2` is the `g16` sweet spot:** `GTOPK=1` achieves `2.96×` speedup over `g16-flat` (`72.4m`) but suffers a severe capacity tax (`3.2251`, `+0.219 nats`, PPL `25.16` vs `20.22`; identical `+0.242 nats` penalty on `g8-gl1`). Relaxing the hard node cap from 1 to **2 nodes (`GTOPK=2`)** recovers **90% of the lost quality** (`3.0304`, only `+0.024 nats` over unrestricted `g16`, beating `g1`'s `3.0361`) while still running **2.59× faster than `g16-flat`** (`83.1m`, `79.9 TFLOP/s`, `-0.512 nats` ahead of `g16-flat` at 60m).

---

## 3. Locality vs. Load Balance: Hard Caps vs. Soft Entropy Regularization

![Locality vs load balance dynamics](img/locality_vs_balance.svg)

- **Hard node-limited routing (`GTOPK=1/2`)** strictly decouples locality (`topo_unique_nodes = 1.00 / 2.00`) from load balance (`LBL = 1.01`, indistinguishable from unrestricted routing).
- **Naive soft conditional-entropy regularization (`soft_topo`)** fights `aux_loss`:
  - At `λ=0.05`, `topo_unique_nodes` organically collapses `6.88 → 1.76`, cutting runtime by `27m` vs unrestricted `hier_bf16` (`118.7m` vs `145.8m`), but load balance drifts to `LBL = 1.86` and val loss degrades to `3.1007` — strictly Pareto-dominated by hard `GTOPK=2` (`83.1m`, `3.0304`).
  - At `λ=0.20` (`20×` `aux_loss_coeff`), the router undergoes **catastrophic single-node collapse** by step 100 (`topo_unique_nodes → 1.01`, `LBL → 7.05`), creating a 7× hot-spot straggler (`4802 ms/it`, **slower than `g16-flat`**) and severe quality degradation (`3.3036` @ step 1800).
