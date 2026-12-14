#!/bin/bash
#SBATCH --account=lsaiews26
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --time=01:15:00
#SBATCH --output=results/logs/routing-%j.log
set -eu
cd "$SLURM_SUBMIT_DIR"
source env/containers.sh
export TEXT="$SQ/data/war_and_peace.txt"
test -s "$TEXT"
case "$1" in
  1) order="tp4 replicas" ;;
  2) order="replicas tp4" ;;
  *) exit 2 ;;
esac
job="routing-$SLURM_JOB_ID-a${SLURM_RESTART_COUNT:-0}"
for mode in $order; do
  srun --environment="${VLLM_ENV:-vllm}" bash -ec '
    cd "$SLURM_SUBMIT_DIR"
    # Idle replicas must outlive the 15 s aiohttp pool while the hot replica drains.
    export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=60
    python3 -u -m bench.serve.traffic.routing "$@"
  ' bash "$job" "$1" "$mode"
done
python3 -m bench.serve.traffic.routing "$job" "$1" report
