#!/bin/bash
#SBATCH --job-name=smoke
#SBATCH --account=lsaiews26
#SBATCH --partition=debug
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00
#SBATCH --output=results/logs/smoke-%j.log
# Run several training configs back to back in one allocation (debug allows 2 jobs per user).
# sbatch -N 1 bench/smoke.sbatch "g8 grouped_gemm" "g8 grouped_gemm,fp8" "big grouped_gemm,distopt 4"
cd "$SLURM_SUBMIT_DIR"
i=0
for c in "$@"; do
  read -r m l n <<< "$c"
  log=results/logs/train-${SLURM_JOB_ID}_$i.out; i=$((i + 1))
  echo "$(date +%T) $c -> $log"
  MODEL=$m LEVER=$l LAYERS=$n timeout 900 bash bench/train/train.sbatch > $log 2>&1
  echo "$(date +%T) exit $?"
done
