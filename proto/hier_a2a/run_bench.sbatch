#!/bin/bash
#SBATCH --job-name=hier-a2a
#SBATCH --account=lsaiews26
#SBATCH --partition=debug
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:15:00
#SBATCH --output=proto/hier_a2a/bench-%j.out
set -e
cd "$SLURM_SUBMIT_DIR"
source env/containers.sh

export MASTER_ADDR=$(scontrol show hostnames $SLURM_NODELIST | head -n1)
export MASTER_PORT=29517

echo "HIER_A2A_BENCH nodes=$SLURM_NNODES gpus=$SLURM_NTASKS nodelist=$SLURM_NODELIST"
srun --environment=pytorch bash -c 'export TRITON_CACHE_DIR="/tmp/triton_cache_${SLURM_JOB_ID}_${SLURM_PROCID}"; python proto/hier_a2a/bench_hier.py'
