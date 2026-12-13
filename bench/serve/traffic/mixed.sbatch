#!/bin/bash
#SBATCH --account=lsaiews26
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --time=01:15:00
#SBATCH --output=results/logs/mixed-%j.log
set -eu
cd "$SLURM_SUBMIT_DIR"
source env/containers.sh
export TEXT="$SQ/data/war_and_peace.txt"
test -s "$TEXT"
case "$1" in
  1) order="2048 8192 32768" ;;
  2) order="32768 8192 2048" ;;
  *) exit 2 ;;
esac
job="mixed-$SLURM_JOB_ID-a${SLURM_RESTART_COUNT:-0}"
for budget in $order; do
  srun --environment="${VLLM_ENV:-vllm}" bash -ec '
    cd "$SLURM_SUBMIT_DIR"
    python3 -u -m bench.serve.traffic.mixed "$@"
  ' bash "$job" "$1" "$budget"
done
python3 -m bench.serve.traffic.mixed "$job" "$1" report
