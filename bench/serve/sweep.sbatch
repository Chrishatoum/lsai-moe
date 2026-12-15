#!/bin/bash
#SBATCH --account=lsaiews26
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --time=01:00:00
#SBATCH --partition=preemptable
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=results/logs/sweep-%j.log
# Several serving lever sets back to back in one allocation (one queue slot, one model download).
# bench/submit.sh sweep HF_MODEL ["LEVER LEVER ..."] [TIME]; SMOKE=1 for a short check on the debug partition; NODES=2 for dp levers over 2 nodes.
cd "$SLURM_SUBMIT_DIR"
source env/containers.sh
SMODEL=${SMODEL:-Qwen/Qwen3-30B-A3B}; LEVERS=${LEVERS:-baseline ep cudagraph cudagraph,ep}; GPUS=${GPUS:-4}
IN=${IN:-1024}; OUT=${OUT:-512}; CONCS=${CONCS:-32 256}; WAVES=${WAVES:-2}; REPS=${REPS:-2}; TAG=BENCH
DATA=${DATA:-random}; TEXT=$SQ/data/war_and_peace.txt  # DATA=text: real-text prompts instead of random tokens
# SMOKE: tiny workload, header SMOKE instead of BENCH so parse.py skips it
[ -n "$SMOKE" ] && { OUT=64; CONCS=8; REPS=1; TAG=SMOKE; }

# released quantised checkpoints for the fp8w and int4w levers
case $SMODEL in
  Qwen/Qwen3-30B-A3B) FP8W=${FP8W:-Qwen/Qwen3-30B-A3B-FP8}; INT4W=${INT4W:-RedHatAI/Qwen3-30B-A3B-quantized.w4a16} ;;
esac
for l in ${LEVERS//,/ }; do
  case $l in
    baseline|cudagraph|ep|fp8kv|prefix|chunk[0-9]*|attn[a-z]*|rr|ebal|eplb|dp|uniform|cg[0-9]*|pbal|gpu1) ;;
    place*) [ -s results/placement/${SMODEL##*/}-${l#place}.json ] || { echo "no map results/placement/${SMODEL##*/}-${l#place}.json"; exit 1; } ;;
    moecfg*) [ -d results/moe_configs/${l#moecfg} ] || { echo "no folder results/moe_configs/${l#moecfg}"; exit 1; } ;;
    fp8tp) [ -n "$FP8W" ] || { echo "no FP8 checkpoint known for $SMODEL, set FP8W"; exit 1; } ;;
    fp8w) [ -n "$FP8W" ] || { echo "no FP8 checkpoint known for $SMODEL, set FP8W"; exit 1; } ;;
    int4w) [ -n "$INT4W" ] || { echo "no INT4 checkpoint known for $SMODEL, set INT4W"; exit 1; } ;;
    *) echo "unknown lever $l"; exit 1 ;;
  esac
done
NODES=$SLURM_NNODES; HEAD=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -1); STOPDIR=$SQ/stop-$SLURM_JOB_ID
if [ $NODES -gt 1 ]; then  # only one engine per GPU spans nodes
  for L in $LEVERS; do [[ ,$L, == *,dp,* ]] || { echo "on $NODES nodes every setting needs dp: $L"; exit 1; }; done
  mkdir -p $STOPDIR
fi
if [ $DATA = text ] && [ ! -s $TEXT ]; then
  mkdir -p $SQ/data
  for u in https://gutenberg.pglaf.org/2/6/0/2600/2600-0.txt https://www.gutenberg.org/files/2600/2600-0.txt; do
    curl -sfL -m 120 -o $TEXT $u && break
  done
  [ "$(wc -c < $TEXT)" -gt 3000000 ] || { echo "text download failed"; rm -f $TEXT; exit 1; }
fi
GPATH=
if [[ $SMODEL =~ ^g[0-9]+$ ]]; then  # training granularity model, config written to scratch, random weights
  GPATH=$SQ/gmodels/$SMODEL
  srun -N1 -n1 --environment=vllm python3 bench/serve/gmodel.py $SMODEL $GPATH || exit 1
fi
echo "sweep model=$SMODEL levers=[$LEVERS] concs=[$CONCS] waves=$WAVES reps=$REPS in=$IN out=$OUT data=$DATA tag=$TAG"

srun --environment=vllm /usr/bin/env REPO="$PWD" JOB=$SLURM_JOB_ID TAG=$TAG SMODEL="$SMODEL" LEVERS="$LEVERS" GPUS=$GPUS NODES=$NODES HEAD=$HEAD STOPDIR=$STOPDIR GPATH=$GPATH \
  IN=$IN OUT=$OUT CONCS="$CONCS" WAVES=$WAVES REPS=$REPS DATA=$DATA TEXT=$TEXT FP8W=$FP8W INT4W=$INT4W \
  EPLB_STEPS=${EPLB_STEPS:-500} START_TIMEOUT=${START_TIMEOUT:-1500} BENCH_TIMEOUT=${BENCH_TIMEOUT:-600} \
  bash bench/serve/sweep.sh
