#!/bin/bash
# Submit the 13-run 8-node FineWeb-Edu iso-wall-clock & iso-token granularity campaign.
# Each run trains 3,000 steps (GBS=128, seq=4096 -> 1.573B tokens) on 32x GH200 (8 nodes),
# evaluating held-out validation loss (50M disjoint FineWeb-Edu tokens) every 200 steps.
set -e
cd "$(dirname "$0")/../.."

ITERS=${ITERS:-3000}
EVAL_INTERVAL=${EVAL_INTERVAL:-200}
EVAL_ITERS=${EVAL_ITERS:-20}
LOG_INTERVAL=${LOG_INTERVAL:-25}
PART=${PART:-preemptable}

sub() {
  local name=$1 model=$2 dispatch=$3 lever=$4 gtopk=$5 topo=$6 ep=$7 tlim=$8
  MODEL=$model DISPATCH=$dispatch LEVER=$lever GTOPK=$gtopk TOPO_COEFF=$topo EP=$ep \
  ITERS=$ITERS EVAL_INTERVAL=$EVAL_INTERVAL EVAL_ITERS=$EVAL_ITERS LOG_INTERVAL=$LOG_INTERVAL \
    sbatch -p "$PART" -N 8 --time="$tlim" --job-name="$name" --export=ALL exp/iso_wallclock/train_exp.sbatch
}

# 1. Flat all-to-all (stock Megatron grouped_gemm) across granularity
sub iso-g1-flat        g1  flat      grouped_gemm             1 0.0  8  02:30:00
sub iso-g4-flat        g4  flat      grouped_gemm             1 0.0  32 03:00:00
sub iso-g8-flat        g8  flat      grouped_gemm             1 0.0  32 03:30:00
sub iso-g16-flat       g16 flat      grouped_gemm             1 0.0  32 04:30:00

# 2. Hierarchical deduplicating dispatch (unrestricted)
sub iso-g4-hier        g4  hier_bf16 grouped_gemm             1 0.0  32 03:00:00
sub iso-g8-hier        g8  hier_bf16 grouped_gemm             1 0.0  32 03:00:00
sub iso-g16-hier       g16 hier_bf16 grouped_gemm             1 0.0  32 03:30:00

# 3. FP8 Stage-1 inter-node transport ablation
sub iso-g16-hierfp8    g16 hier_fp8  grouped_gemm             1 0.0  32 03:30:00

# 4. Hard node-limited routing (GTOPK=1 and GTOPK=2)
sub iso-g8-hier-gl1    g8  hier_bf16 grouped_gemm,grouplimit  1 0.0  32 02:30:00
sub iso-g16-hier-gl1   g16 hier_bf16 grouped_gemm,grouplimit  1 0.0  32 02:30:00
sub iso-g16-hier-gl2   g16 hier_bf16 grouped_gemm,grouplimit  2 0.0  32 03:00:00

# 5. Soft mutual-information topology-aware routing (Pareto sweep)
sub iso-g16-topo005    g16 hier_bf16 grouped_gemm             1 0.05 32 03:30:00
sub iso-g16-topo020    g16 hier_bf16 grouped_gemm             1 0.20 32 03:30:00
