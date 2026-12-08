#!/bin/bash
#SBATCH --account=lsaiews26
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --time=01:30:00
#SBATCH --output=results/logs/spec-%j.log
set -eu
cd "$SLURM_SUBMIT_DIR"
source env/containers.sh
case ${1:-} in
  qwen) SMODEL=Qwen/Qwen3-30B-A3B; SPEC_HEAD=RedHatAI/Qwen3-30B-A3B-speculator.eagle3 ;;
  gptoss) SMODEL=openai/gpt-oss-120b; SPEC_HEAD=RedHatAI/gpt-oss-120b-speculator.eagle3 ;;
  *) echo "Expected qwen or gptoss" >&2; exit 2 ;;
esac
export SMODEL SPEC_HEAD REPO="$PWD" TEXT="$SQ/data/war_and_peace.txt"
test -s "$TEXT"
export JOB="spec-${SLURM_JOB_ID}-a${SLURM_RESTART_COUNT:-0}" TAG=BENCH DATA=text
export LEVERS="cudagraph,spec cudagraph" GPUS=4 IN=1024 OUT=512 REPS=2 WAVES=2
export CONCS="8 32 128 256 512" START_TIMEOUT=1500 BENCH_TIMEOUT=900
srun --environment="${VLLM_ENV:-vllm}" bash -ec '
  export BENCH_LIB=$(mktemp -d)
  trap '\''rm -rf "$BENCH_LIB"'\'' EXIT
  cd "$REPO"
  bash bench/serve/sweep.sh
'
python3 -m bench.serve.spec.report "$JOB" "$SMODEL"
