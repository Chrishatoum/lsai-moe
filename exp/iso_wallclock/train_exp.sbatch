#!/bin/bash
#SBATCH --job-name=iso-moe
#SBATCH --account=lsaiews26
#SBATCH --partition=preemptable
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --time=02:30:00
#SBATCH --output=exp/iso_wallclock/logs/exp-%j.out
set -e
cd "$SLURM_SUBMIT_DIR"
mkdir -p exp/iso_wallclock/logs
source env/containers.sh

MODEL=${MODEL:-g16}
DISPATCH=${DISPATCH:-hier_bf16}   # flat | hier_bf16 | hier_fp8
LEVER=${LEVER:-grouped_gemm}      # e.g. grouped_gemm or grouped_gemm,grouplimit
GTOPK=${GTOPK:-1}
TOPO_COEFF=${TOPO_COEFF:-0.0}
EP=${EP:-$SLURM_NTASKS}
ITERS=${ITERS:-3000}              # 3000 * 128 * 4096 = 1.57B tokens
WARMUP_ITERS=${WARMUP_ITERS:-$((ITERS <= 100 ? ITERS / 5 : 100))}
EVAL_INTERVAL=${EVAL_INTERVAL:-200}
EVAL_ITERS=${EVAL_ITERS:-20}
LOG_INTERVAL=${LOG_INTERVAL:-20}
DATA_DIR=${DATA_DIR:-/iopsstor/scratch/cscs/course_00628/data/fineweb_edu}
EXIT_MINS=${EXIT_MINS:-0}

# Real-data model definitions (NO --moe-router-force-load-balancing!)
H=2048; HEADS=16; SEQ=${SEQ:-4096}; L=16
case $MODEL in
  dense) MODEL_ARGS=(--ffn-hidden-size 8192) ;;
  g1)  MODEL_ARGS=(--num-experts 8   --moe-router-topk 1  --moe-ffn-hidden-size 8192 --moe-router-pre-softmax) ;;
  g2)  MODEL_ARGS=(--num-experts 16  --moe-router-topk 2  --moe-ffn-hidden-size 4096) ;;
  g4)  MODEL_ARGS=(--num-experts 32  --moe-router-topk 4  --moe-ffn-hidden-size 2048) ;;
  g8)  MODEL_ARGS=(--num-experts 64  --moe-router-topk 8  --moe-ffn-hidden-size 1024) ;;
  g16) MODEL_ARGS=(--num-experts 128 --moe-router-topk 16 --moe-ffn-hidden-size 512) ;;
  *) echo "unknown MODEL=$MODEL"; exit 1 ;;
esac
LAYERS=${LAYERS:-$L}
MODEL_ARGS+=(
  --num-layers $LAYERS --hidden-size $H --num-attention-heads $HEADS
  --seq-length $SEQ --max-position-embeddings $SEQ
  --swiglu --normalization RMSNorm --position-embedding-type rope
  --disable-bias-linear --untie-embeddings-and-output-weights
)
[ "$MODEL" = dense ] || MODEL_ARGS+=(
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-2
  --moe-z-loss-coeff 1e-3 --moe-router-dtype fp32
)

source bench/train/levers.sh
MBS=1; GBS=$((SLURM_NTASKS * 4))

echo "ISO_EXP model=$MODEL dispatch=$DISPATCH lever=$LEVER gtopk=$GTOPK topo_coeff=$TOPO_COEFF nodes=$SLURM_NNODES gpus=$SLURM_NTASKS ep=$EP seq=$SEQ gbs=$GBS layers=$LAYERS iters=$ITERS"

ARGS=(
  "${MODEL_ARGS[@]}" "${LEVER_ARGS[@]}"
  --expert-model-parallel-size $EP --expert-tensor-parallel-size 1
  --micro-batch-size $MBS --global-batch-size $GBS --train-iters $ITERS
  --lr 3e-4 --min-lr 3e-5 --lr-warmup-iters $WARMUP_ITERS --lr-decay-style cosine
  --weight-decay 0.1 --clip-grad 1.0 --adam-beta1 0.9 --adam-beta2 0.95
  --bf16 --transformer-impl transformer_engine --seed 42
  --train-data-path 1.0 "$DATA_DIR/train_text_document"
  --valid-data-path 1.0 "$DATA_DIR/valid_text_document"
  --test-data-path  1.0 "$DATA_DIR/valid_text_document"
  --tokenizer-type NullTokenizer --vocab-size 50256 --make-vocab-size-divisible-by 128
  --num-workers 2
  --eval-interval $EVAL_INTERVAL --eval-iters $EVAL_ITERS
  --log-interval $LOG_INTERVAL --log-throughput
)
[ "$EXIT_MINS" -gt 0 ] && ARGS+=(--exit-duration-in-mins $EXIT_MINS)

export MASTER_ADDR=$(scontrol show hostnames $SLURM_NODELIST | head -n1) MASTER_PORT=29541
export CUDA_DEVICE_MAX_CONNECTIONS=$CDMC
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

srun --environment=pytorch bash -c "
  export PATH=\$(echo \"\$PATH\" | tr : '\n' | grep -vE 'conda|miniforge|mamba' | paste -sd: -)
  unset PYTHONHOME CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_EXE CONDA_SHLVL CONDA_PYTHON_EXE
  export RANK=\$SLURM_PROCID LOCAL_RANK=\$SLURM_LOCALID WORLD_SIZE=\$SLURM_NTASKS
  export PYTHONPATH=$MEGATRON MEGATRON=$MEGATRON
  export DISPATCH=$DISPATCH TOPO_COEFF=$TOPO_COEFF TOPO_NUM_NODES=$SLURM_NNODES
  export TRITON_CACHE_DIR=/tmp/triton_cache_\${SLURM_JOB_ID}_\${SLURM_PROCID}
  [ \"\$SLURM_PROCID\" = 0 ] && echo \"PYTHON=\$(command -v python) (\$(python --version 2>&1))\"
  python exp/iso_wallclock/run_exp.py ${ARGS[*]}"
