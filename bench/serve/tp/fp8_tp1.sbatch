#!/bin/bash
#SBATCH --job-name=qwen-fp8-tp1
#SBATCH --account=lsaiews26
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=results/logs/fp8-tp1-%j.log
bash "$SLURM_SUBMIT_DIR/bench/serve/tp/fp8.sh" 1
