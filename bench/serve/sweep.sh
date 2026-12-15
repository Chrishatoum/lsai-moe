#!/bin/bash
# Runs inside the vLLM container, started by sweep.sbatch.
# One server start per lever set, then every concurrency x repeat against it.
# Each point writes results/logs/serve-<job>_<setting>_c<conc>_r<rep>.out; a requeued (preempted) job skips finished points.
# On several nodes (dp levers only) node 0 serves and benchmarks; the others run headless engines until node 0 is done.
cd "$REPO"
PORT=8000; i=0; RANK=${SLURM_PROCID:-0}; NODES=${NODES:-1}
# compile caches in home are shared by all nodes; two nodes writing the same kernel files fail with "Stale file handle"
[ $NODES -gt 1 ] && export VLLM_CACHE_ROOT=/tmp/vllm-$JOB TRITON_CACHE_DIR=/tmp/triton-$JOB TORCHINDUCTOR_CACHE_DIR=/tmp/inductor-$JOB
done_() { grep -q '^bench exit 0' "$1" 2> /dev/null; }
stop_server() {
  kill $PID 2> /dev/null; wait $PID 2> /dev/null
  pkill -9 -f "VLLM::" 2> /dev/null; pkill -9 -f "vllm serve" 2> /dev/null
  for _ in $(seq 30); do  # GPUs must be empty before the next server starts
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | sort -n | tail -1)
    [ "${used:-0}" -lt 2000 ] && break
    sleep 2
  done
}

header() { echo "$TAG kind=serve model=$SMODEL lever=$LEVER gpus=$NG nodes=$NODES in=$IN out=$OUT n=$2 rate=inf conc=$1 rep=$3 data=$DATA ckpt=$CKPT"; }

BPATH=$PYTHONPATH
DSET=(--dataset-name random --random-input-len $IN --random-output-len $OUT)
if [ $DATA = text ] && [ $RANK = 0 ]; then  # prompts only on the node that benchmarks
  PROMPTS=${TEXT%.txt}-${SMODEL##*/}-$IN.jsonl
  [ -z "${PROMPT_DIR:-}" ] || PROMPTS="$PROMPT_DIR/${PROMPTS##*/}"
  python3 bench/serve/prompts.py $TEXT "$SMODEL" $IN $PROMPTS || exit 1
  # the custom dataset loader needs pandas, which the container lacks
  LIB=${BENCH_LIB:-${TEXT%/*}/pylib}
  [ -d $LIB/pandas ] || python3 -m pip install -q --no-deps --target $LIB "pandas<3" python-dateutil pytz tzdata six
  BPATH=$LIB${PYTHONPATH:+:$PYTHONPATH}
  PYTHONPATH=$BPATH python3 -c "import pandas; pandas.read_json('$PROMPTS', lines=True)['prompt']" || exit 1
  DSET=(--dataset-name custom --dataset-path $PROMPTS --custom-output-len $OUT --skip-chat-template)
fi

CLIENT_FLAGS=()
CLIENT=(vllm)
if [ -n "${GRAPH_TRACE:-}" ]; then
  CLIENT=(python3 -m bench.serve.spec.graph_client)
fi
if [ -n "${SPEC_HEAD:-}" ]; then
  CLIENT_FLAGS+=(--temperature 0)
fi

BAL=(--enable-eplb --eplb-config.log_balancedness true --eplb-config.log_balancedness_interval 50)
MAXC=$(echo $CONCS | tr ' ' '\n' | sort -n | tail -1)

# Both EAGLE-3 arms need the same sequence limit even at low concurrency.
if [ -n "${SPEC_HEAD:-}" ] && [ "$MAXC" -lt 512 ]; then MAXC=512; fi
FIRST_REP=${FIRST_REP:-1}
REPEATS=$(seq "$FIRST_REP" "$((FIRST_REP + REPS - 1))")

for LEVER in $LEVERS; do
  FLAGS=(--max-model-len $((IN + OUT + 128)) --port $PORT)
  EAGER=1; PREFIX=0; CKPT=${GPATH:-$SMODEL}; TP=$GPUS; DP=1; SENV=(); PATCHES=; MOECFG=; NG=$((GPUS * NODES))
  [ -n "$GPATH" ] && FLAGS+=(--load-format dummy)  # g1..g16 granularity models: random weights
  [ -z "${GRAPH_TRACE:-}" ] || FLAGS+=(--worker-cls bench.serve.spec.graph_worker.GraphWorker)
  if [ -n "${SPEC_HEAD:-}" ] && [ -n "${SPEC_GPU_MEMORY:-}" ]; then
    FLAGS+=(--gpu-memory-utilization "$SPEC_GPU_MEMORY")
  fi
  for l in ${LEVER//,/ }; do
    case $l in
      baseline) ;;
      cudagraph) EAGER=0 ;;
      spec|spec2)
        drafts=${l#spec}
        spec_json=$(python3 -c 'import json,sys; print(json.dumps(dict(method="eagle3", model=sys.argv[1], num_speculative_tokens=int(sys.argv[2]))))' "${SPEC_HEAD:?missing EAGLE-3 head}" "${drafts:-5}") || exit 1
        FLAGS+=(--speculative-config "$spec_json") ;;
      ep) FLAGS+=(--enable-expert-parallel) ;;
      fp8kv) FLAGS+=(--kv-cache-dtype fp8) ;;
      prefix) PREFIX=1 ;;
      fp8w) CKPT=$FP8W ;;
      int4w) CKPT=$INT4W ;;
      chunk*) FLAGS+=(--max-num-batched-tokens ${l#chunk}) ;;
      attn*) FLAGS+=(--attention-backend ${l#attn}) ;;
      rr) FLAGS+=(--expert-placement-strategy round_robin) ;;
      cg[0-9]*) FLAGS+=(--max-cudagraph-capture-size ${l#cg}) ;;
      dp) DP=$((GPUS * NODES)); TP=1 ;;  # one engine per GPU for attention; the MoE layers exchange tokens (all-gather + reduce-scatter)
      gpu1) TP=1; NG=1; SENV+=(CUDA_VISIBLE_DEVICES=0) ;;  # one GPU, no communication; load scaled to a quarter
      uniform) SENV+=(VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random) ;;  # router replaced by uniform random experts
      pbal) PATCHES+=,bal; SENV+=(MOE_LOAD_DUMP=results/logs/load-${JOB}_${LEVER//,/+}.jsonl) ;;
      place*) PATCHES+=,place; SENV+=(MOE_EXPERT_MAP=results/placement/${SMODEL##*/}-${l#place}.json) ;;
      fp8tp) PATCHES+=,fp8tp; CKPT=$FP8W; FLAGS+=(--moe-backend triton) ;;
      moecfg*) MOECFG=$REPO/results/moe_configs/${l#moecfg}; SENV+=(VLLM_TUNED_CONFIG_FOLDER=$MOECFG) ;;  # Triton MoE kernel settings
      ebal) FLAGS+=("${BAL[@]}" --eplb-config.step_interval 1000000000) ;;  # log only, never move experts
      eplb) FLAGS+=("${BAL[@]}" --eplb-config.window_size $EPLB_STEPS --eplb-config.step_interval $EPLB_STEPS) ;;
    esac
  done
  FLAGS+=(--tensor-parallel-size $TP); [ $DP -gt 1 ] && FLAGS+=(--data-parallel-size $DP)
  [ $NODES -gt 1 ] && FLAGS+=(--data-parallel-size-local $GPUS --data-parallel-address $HEAD --data-parallel-rpc-port 13345)
  [ $RANK -gt 0 ] && FLAGS+=(--headless --data-parallel-start-rank $((RANK * GPUS)))
  [ $EAGER = 1 ] && FLAGS+=(--enforce-eager)
  [ $PREFIX = 0 ] && FLAGS+=(--no-enable-prefix-caching)
  [ $CKPT != $SMODEL ] && FLAGS+=(--served-model-name $SMODEL)  # same name, prompts and client for every checkpoint
  [ $MAXC -gt 256 ] && FLAGS+=(--max-num-seqs $MAXC)
  [ -n "$PATCHES" ] && SENV+=(PYTHONPATH=$REPO/bench/serve/overlay${PYTHONPATH:+:$PYTHONPATH} MOE_PATCHES=${PATCHES#,})  # our vLLM plugin
  base=results/logs/serve-${JOB}_${LEVER//,/+}; todo=0
  for C in $CONCS; do C=$((C * NG / (GPUS * NODES))); for R in $REPEATS; do done_ ${base}_c${C}_r$R.out || todo=1; done; done
  [ $todo = 0 ] && { echo "$(date +%T) $LEVER already done"; continue; }

  slog=results/logs/vllm-server-${JOB}_${LEVER//,/+}.log
  STOP=$STOPDIR/${LEVER//,/+}_${SLURM_RESTART_COUNT:-0}  # node 0 is done with this setting (per attempt)
  if [ $RANK -gt 0 ]; then
    echo "$(date +%T) node $RANK headless $LEVER: vllm serve $CKPT ${FLAGS[*]}"
    env "${SENV[@]}" vllm serve "$CKPT" "${FLAGS[@]}" > "${slog%.log}_n$RANK.log" 2>&1 &
    PID=$!
    while kill -0 $PID 2> /dev/null && [ ! -e $STOP ]; do sleep 5; done
    [ -e $STOP ] || touch $STOP.dead  # tell node 0 not to wait
    stop_server; continue
  fi
  echo "$(date +%T) start $LEVER: ${SENV[*]} vllm serve $CKPT ${FLAGS[*]}"
  env "${SENV[@]}" vllm serve "$CKPT" "${FLAGS[@]}" > "$slog" 2>&1 &
  PID=$!; SECONDS=0; UP=0
  while kill -0 $PID 2> /dev/null && [ $SECONDS -lt $START_TIMEOUT ]; do
    curl -sf localhost:$PORT/health > /dev/null && { UP=1; break; }
    [ -e $STOP.dead ] && break
    sleep 5
  done
  for p in ${PATCHES//,/ }; do  # the patched code must be the code that runs
    grep -q "MOE_PATCH applied: $p " "$slog" || { echo "patch $p not active"; UP=0; }
  done
  [ -n "$MOECFG" ] && ! grep -q "Using configuration from $MOECFG/" "$slog" && { echo "MoE settings in $MOECFG not used"; UP=0; }
  echo "$(date +%T) server up=$UP after ${SECONDS}s"

  if [ $UP = 0 ]; then
    out=${base}_fail.out
    { header - 0 0; echo "server did not start, see $slog"; tail -n 40 "$slog"; } > "$out"
  else
    [ -s ${base}_fail.out ] && : > ${base}_fail.out  # an earlier attempt failed, this one is up
    # same greedy completion for every setting: patched servers must give the same text as unpatched ones
    curl -s -m 120 localhost:$PORT/v1/completions -H "Content-Type: application/json" \
      -d "{\"model\": \"$SMODEL\", \"prompt\": \"The history of the Roman Empire\", \"max_tokens\": 64, \"temperature\": 0}" \
      > results/logs/text-${JOB}_${LEVER//,/+}.json
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,power.draw,memory.used --format=csv,noheader,nounits -l 1 \
      > results/logs/gpu-${JOB}_${LEVER//,/+}.csv 2> /dev/null &
    SMI=$!; FRESH=1
    for C in $CONCS; do
      C=$((C * NG / (GPUS * NODES)))  # same requests per GPU for the one-GPU control
      for R in $REPEATS; do
        out=${base}_c${C}_r$R.out
        done_ $out && continue
        N=$((C * WAVES)); i=$((i + 1))
        W=0; [ "$R" = "$FIRST_REP" -o $FRESH = 1 ] && W=$C; FRESH=0  # warm up also on the first point after a requeue
        echo "$(date +%T) $LEVER conc=$C rep=$R -> $out"
        {
          header $C $N $R
          PYTHONPATH=$BPATH timeout $BENCH_TIMEOUT "${CLIENT[@]}" bench serve --model "$SMODEL" ${GPATH:+--tokenizer $GPATH} --port $PORT "${DSET[@]}" \
            "${CLIENT_FLAGS[@]}" --num-prompts $N --request-rate inf \
            --max-concurrency $C --num-warmups $W --seed $R \
            --percentile-metrics ttft,tpot,itl --metric-percentiles 50,90,99 --ignore-eos
          echo "bench exit $?"
        } > "$out" 2>&1
      done
    done
    kill $SMI 2> /dev/null
  fi

  [ $NODES -gt 1 ] && touch $STOP
  stop_server
done
echo "$(date +%T) done, $i points run"
