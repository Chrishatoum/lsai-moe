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
case ${2:-full} in
  full) ;;
  graph-a|graph-b)
    [ "$1" = qwen ] || exit 2
    export JOB="spec-${2}-${SLURM_JOB_ID}-a${SLURM_RESTART_COUNT:-0}" GRAPH_SWEEP=1 REPS=1
    if [ "$2" = graph-a ]; then
      export FIRST_REP=1 CONCS="32 64 80 96 128"
      export LEVERS="cudagraph,spec cudagraph,spec,cg1024 cudagraph cudagraph,spec2"
    else
      export FIRST_REP=2 CONCS="128 96 80 64 32"
      export LEVERS="cudagraph,spec2 cudagraph cudagraph,spec,cg1024 cudagraph,spec"
    fi
    ;;
  lowload-a|lowload-b)
    [ "$1" = gptoss ] || exit 2
    export JOB="spec-${2}-${SLURM_JOB_ID}-a${SLURM_RESTART_COUNT:-0}" CONCS="8 32"
    if [ "$2" = lowload-a ]; then
      export FIRST_REP=3 LEVERS="cudagraph cudagraph,spec"
    else
      export FIRST_REP=5 LEVERS="cudagraph,spec cudagraph"
    fi
    ;;
  retry512)
    export JOB="spec-retry512-${SLURM_JOB_ID}-a${SLURM_RESTART_COUNT:-0}" CONCS=512 LEVERS=cudagraph,spec
    if [ "$1" = qwen ]; then export REPS=1; else export SPEC_GPU_MEMORY=0.82; fi
    ;;
  *) echo "Expected full, graph-a, graph-b, lowload-a, lowload-b, or retry512" >&2; exit 2 ;;
esac
srun --environment="${VLLM_ENV:-vllm}" bash -ec '
  export BENCH_LIB=$(mktemp -d)
  trap '\''rm -rf "$BENCH_LIB"'\'' EXIT
  cd "$REPO"
  if [ -n "${GRAPH_SWEEP:-}" ]; then
    export GRAPH_TRACE="$BENCH_LIB/dispatch.log" PYTHONPATH="$REPO:${PYTHONPATH:-}"
    export PROMPT_DIR="$BENCH_LIB"
  fi
  bash bench/serve/sweep.sh
'
if [ -n "${GRAPH_SWEEP:-}" ]; then
  python3 -m bench.serve.spec.graph_report "$JOB" "$FIRST_REP"
elif [ "${2:-full}" = retry512 ]; then
  python3 -m bench.serve.spec.check_retry "$JOB" "$SMODEL" "$REPS"
elif [[ ${2:-full} = lowload-* ]]; then
  python3 -m bench.serve.spec.lowload "$JOB" "$FIRST_REP"
else
  python3 -m bench.serve.spec.report "$JOB" "$SMODEL"
fi
