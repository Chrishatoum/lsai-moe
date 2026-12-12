#!/bin/bash
# Runs inside the vLLM container, started by sweep.sbatch.
# One server start per lever set, then every concurrency x repeat against it.
# Each benchmark writes its own results/logs/serve-<job>_<i>.out, so a crash or timeout loses one point only.
cd "$REPO"
PORT=8000; i=0

header() { echo "$TAG kind=serve model=$SMODEL lever=$LEVER gpus=$GPUS in=$IN out=$OUT n=$2 rate=inf conc=$1 rep=$3 data=$DATA"; }

BPATH=$PYTHONPATH
DSET=(--dataset-name random --random-input-len $IN --random-output-len $OUT)
if [ $DATA = text ]; then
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

for LEVER in $LEVERS; do
  FLAGS=(--tensor-parallel-size $GPUS --max-model-len $((IN + OUT + 128)) --port $PORT)
  [ -z "${SPEC_HEAD:-}" ] || FLAGS+=(--max-num-seqs 512)
  [ -z "${GRAPH_TRACE:-}" ] || FLAGS+=(--worker-cls bench.serve.spec.graph_worker.GraphWorker)
  if [ -n "${SPEC_HEAD:-}" ] && [ -n "${SPEC_GPU_MEMORY:-}" ]; then
    FLAGS+=(--gpu-memory-utilization "$SPEC_GPU_MEMORY")
  fi
  EAGER=1; PREFIX=0
  for l in ${LEVER//,/ }; do
    case $l in
      baseline) ;;
      cudagraph) EAGER=0 ;;
      spec|spec2)
        drafts=${l#spec}
        spec_json=$(python3 -c 'import json,sys; print(json.dumps(dict(method="eagle3", model=sys.argv[1], num_speculative_tokens=int(sys.argv[2]))))' "${SPEC_HEAD:?missing EAGLE-3 head}" "${drafts:-5}") || exit 1
        FLAGS+=(--speculative-config "$spec_json") ;;
      cg1024) FLAGS+=(--max-cudagraph-capture-size 1024) ;;
      ep) FLAGS+=(--enable-expert-parallel) ;;
      fp8kv) FLAGS+=(--kv-cache-dtype fp8) ;;
      prefix) PREFIX=1 ;;
    esac
  done
  [ $EAGER = 1 ] && FLAGS+=(--enforce-eager)
  [ $PREFIX = 0 ] && FLAGS+=(--no-enable-prefix-caching)

  slog=results/logs/vllm-server-${JOB}_${LEVER//,/+}.log
  echo "$(date +%T) start $LEVER: vllm serve $SMODEL ${FLAGS[*]}"
  vllm serve "$SMODEL" "${FLAGS[@]}" > "$slog" 2>&1 &
  PID=$!; SECONDS=0; UP=0
  while kill -0 $PID 2> /dev/null && [ $SECONDS -lt $START_TIMEOUT ]; do
    curl -sf localhost:$PORT/health > /dev/null && { UP=1; break; }
    sleep 5
  done
  echo "$(date +%T) server up=$UP after ${SECONDS}s"

  if [ $UP = 0 ]; then
    out=results/logs/serve-${JOB}_$i.out; i=$((i + 1))
    { header - 0 0; echo "server did not start, see $slog"; tail -n 40 "$slog"; } > "$out"
  else
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,power.draw,memory.used --format=csv,noheader,nounits -l 1 \
      > results/logs/gpu-${JOB}_${LEVER//,/+}.csv 2> /dev/null &
    SMI=$!
    for C in $CONCS; do
      for R in $(seq "${FIRST_REP:-1}" "$(( ${FIRST_REP:-1} + REPS - 1 ))"); do
        out=results/logs/serve-${JOB}_$i.out; i=$((i + 1))
        N=$((C * WAVES)); W=0; [ "$R" = "${FIRST_REP:-1}" ] && W=$C
        echo "$(date +%T) $LEVER conc=$C rep=$R -> $out"
        {
          header $C $N $R
          PYTHONPATH=$BPATH timeout $BENCH_TIMEOUT "${CLIENT[@]}" bench serve --model "$SMODEL" --port $PORT "${DSET[@]}" \
            "${CLIENT_FLAGS[@]}" --num-prompts $N --request-rate inf \
            --max-concurrency $C --num-warmups $W --seed $R \
            --percentile-metrics ttft,tpot,itl --metric-percentiles 50,90,99 --ignore-eos
          echo "bench exit $?"
        } > "$out" 2>&1
      done
    done
    kill $SMI 2> /dev/null
  fi

  kill $PID 2> /dev/null; wait $PID 2> /dev/null
  pkill -9 -f "VLLM::" 2> /dev/null; pkill -9 -f "vllm serve" 2> /dev/null
  for _ in $(seq 30); do  # GPUs must be empty before the next server starts
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | sort -n | tail -1)
    [ "${used:-0}" -lt 2000 ] && break
    sleep 2
  done
done
echo "$(date +%T) done, $i result files"
