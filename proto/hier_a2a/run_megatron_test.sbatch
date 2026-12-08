#!/bin/bash
#SBATCH --job-name=hier-meg
#SBATCH --account=lsaiews26
#SBATCH --partition=debug
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:15:00
#SBATCH --output=proto/hier_a2a/meg-%j.out
set -e
cd "$SLURM_SUBMIT_DIR"
source env/containers.sh

MODEL=${MODEL:-g16}
LEVER=${LEVER:-grouped_gemm,grouplimit}
HIER_MODE=${HIER_MODE:-hier_bf16}  # flat | hier_bf16 | hier_fp8
EP=${EP:-$SLURM_NTASKS}

source bench/train/models.sh
source bench/train/levers.sh
MBS=1; GBS=$((SLURM_NTASKS * 4))

echo "HIER_MEGATRON mode=$HIER_MODE model=$MODEL lever=$LEVER nodes=$SLURM_NNODES gpus=$SLURM_NTASKS ep=$EP seq=$SEQ gbs=$GBS layers=$LAYERS"

ARGS=(
  "${MODEL_ARGS[@]}" "${LEVER_ARGS[@]}"
  --expert-model-parallel-size $EP --expert-tensor-parallel-size 1
  --micro-batch-size $MBS --global-batch-size $GBS --train-iters 15
  --lr 1e-4 --min-lr 1e-5 --lr-decay-style cosine --weight-decay 0.1 --clip-grad 1.0
  --bf16 --transformer-impl transformer_engine
  --mock-data --tokenizer-type NullTokenizer --vocab-size 32000
  --eval-iters 0 --log-interval 1 --log-throughput
)

export MASTER_ADDR=$(scontrol show hostnames $SLURM_NODELIST | head -n1) MASTER_PORT=29523
export CUDA_DEVICE_MAX_CONNECTIONS=$CDMC
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ "$HIER_MODE" = "flat" ]; then
  ENTRY="$MEGATRON/pretrain_gpt.py"
  export HIER_FP8_DISPATCH=0
elif [ "$HIER_MODE" = "hier_bf16" ]; then
  ENTRY="proto/hier_a2a/run_megatron_hier.py"
  export HIER_FP8_DISPATCH=0
elif [ "$HIER_MODE" = "hier_fp8" ]; then
  ENTRY="proto/hier_a2a/run_megatron_hier.py"
  export HIER_FP8_DISPATCH=1
else
  echo "unknown HIER_MODE=$HIER_MODE"; exit 1
fi

srun --environment=pytorch bash -c "
  export RANK=\$SLURM_PROCID LOCAL_RANK=\$SLURM_LOCALID WORLD_SIZE=\$SLURM_NTASKS PYTHONPATH=$MEGATRON MEGATRON=$MEGATRON HIER_FP8_DISPATCH=$HIER_FP8_DISPATCH TRITON_CACHE_DIR=/tmp/triton_cache_\${SLURM_JOB_ID}_\${SLURM_PROCID}
  python $ENTRY ${ARGS[*]}"
