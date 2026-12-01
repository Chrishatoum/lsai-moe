#!/bin/bash
#SBATCH --account=lsaiews26
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00
#SBATCH --output=results/logs/sweep-%j.log
# Several serving lever sets back to back in one allocation (one queue slot, one model download).
# bench/submit.sh sweep HF_MODEL ["LEVER LEVER ..."] [TIME]; SMOKE=1 for a short check on the debug partition.
cd "$SLURM_SUBMIT_DIR"
source env/containers.sh
SMODEL=${SMODEL:-Qwen/Qwen3-30B-A3B}; LEVERS=${LEVERS:-baseline ep cudagraph cudagraph,ep}; GPUS=${GPUS:-4}
IN=${IN:-1024}; OUT=${OUT:-512}; CONCS=${CONCS:-32 256}; WAVES=${WAVES:-2}; REPS=${REPS:-2}; TAG=BENCH
# SMOKE: tiny workload, header SMOKE instead of BENCH so parse.py skips it
[ -n "$SMOKE" ] && { OUT=64; CONCS=8; REPS=1; TAG=SMOKE; }

for l in ${LEVERS//,/ }; do
  case $l in baseline|cudagraph|ep|fp8kv|prefix) ;; *) echo "unknown lever $l"; exit 1 ;; esac
done
echo "sweep model=$SMODEL levers=[$LEVERS] concs=[$CONCS] waves=$WAVES reps=$REPS in=$IN out=$OUT tag=$TAG"

srun --environment=vllm /usr/bin/env REPO="$PWD" JOB=$SLURM_JOB_ID TAG=$TAG SMODEL="$SMODEL" LEVERS="$LEVERS" GPUS=$GPUS \
  IN=$IN OUT=$OUT CONCS="$CONCS" WAVES=$WAVES REPS=$REPS \
  START_TIMEOUT=${START_TIMEOUT:-1500} BENCH_TIMEOUT=${BENCH_TIMEOUT:-600} \
  bash bench/serve/sweep.sh
