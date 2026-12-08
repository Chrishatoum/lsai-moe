#!/bin/bash
#SBATCH --job-name=prep-fineweb
#SBATCH --account=lsaiews26
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=1
#SBATCH --time=00:45:00
#SBATCH --output=exp/iso_wallclock/logs/prep-%j.out
set -e
cd "$SLURM_SUBMIT_DIR"
mkdir -p exp/iso_wallclock/logs
source env/containers.sh

# Mount /capstor/store/cscs/ethz/lsaiews26 read-only inside the container to read FineWeb-Edu parquet + tiktoken cache.
srun --environment=pytorch \
  --container-mounts="/capstor/store/cscs/ethz/lsaiews26:/capstor/store/cscs/ethz/lsaiews26:ro" \
  bash -c "
    set -e
    export PYTHONPATH=$MEGATRON:\${PYTHONPATH:-}
    export MEGATRON=$MEGATRON
    export TIKTOKEN_CACHE_DIR=/capstor/store/cscs/ethz/lsaiews26/tiktoken
    python -c 'import pyarrow, tiktoken' 2>/dev/null || pip install --quiet --target /tmp/pydeps pyarrow tiktoken
    [ -d /tmp/pydeps ] && export PYTHONPATH=/tmp/pydeps:\$PYTHONPATH
    python exp/iso_wallclock/prep_fineweb.py \
      --train-tokens ${TRAIN_TOKENS:-6000000000} \
      --valid-tokens ${VALID_TOKENS:-50000000} \
      --workers ${WORKERS:-64}
  "
