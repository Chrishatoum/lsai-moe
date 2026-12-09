#!/bin/bash
#SBATCH --account=lsaiews26
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00
#SBATCH --partition=preemptable
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/logs/tune-%j.log
# Tune vLLM's MoE kernel settings on the GH200 for each shape "E,N,H,TOPK" (N = expert width per GPU), resumable.
# sbatch [--time=..] bench/serve/tune.sbatch "128,192,2048,8 8,3584,4096,2"; SMOKE=1: 4 settings x 2 batch sizes per GPU.
cd "$SLURM_SUBMIT_DIR"
source env/containers.sh
SHAPES=${1:-128,192,2048,8 8,3584,4096,2}
BM=$SQ/moe_tune/benchmark_moe.py
OUT=results/moe_tune; [ -n "$SMOKE" ] && OUT=$SQ/moe_tune/smoke
if [ ! -s $BM ]; then
  mkdir -p ${BM%/*}
  curl -sfL -m 60 -o $BM https://raw.githubusercontent.com/vllm-project/vllm/v0.27.1/benchmarks/kernels/benchmark_moe.py || { echo "download failed"; exit 1; }
fi
echo "$(date +%T) tune shapes=[$SHAPES] out=$OUT smoke=${SMOKE:-0}"
for s in $SHAPES; do
  srun --environment=vllm /usr/bin/env BM=$BM SMOKE=$SMOKE TRITON_CACHE_DIR=$SQ/moe_tune/triton \
    python3 bench/serve/tune_moe.py $OUT ${s//,/ } || exit 1
  echo "$(date +%T) $s done"
done
