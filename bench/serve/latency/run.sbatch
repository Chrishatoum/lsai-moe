#!/bin/bash
#SBATCH --account=lsaiews26
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --time=01:30:00
#SBATCH --output=results/logs/latency-%j.log
set -eu
cd "$SLURM_SUBMIT_DIR"
case ${1:-} in
  qwen) MODEL=Qwen/Qwen3-30B-A3B ;;
  mixtral) MODEL=mistralai/Mixtral-8x7B-v0.1 ;;
  *) echo "Expected qwen or mixtral" >&2; exit 2 ;;
esac
source env/containers.sh
export MODEL TEXT="$SQ/data/war_and_peace.txt"
test -s "$TEXT"
attempt=${SLURM_RESTART_COUNT:-0}
status=0
srun --environment="${VLLM_ENV:-vllm}" /bin/bash -ec '
  cd "$SLURM_SUBMIT_DIR"
  temp=$(mktemp -d)
  trap '\''rm -rf "$temp"'\'' EXIT
  if ! python3 -c "import pandas" 2>/dev/null; then
    python3 -m pip install -q --no-deps --target "$temp/lib" "pandas<3" python-dateutil pytz tzdata six
    export PYTHONPATH="$temp/lib${PYTHONPATH:+:$PYTHONPATH}"
  fi
  serverlog="results/logs/latency-${SLURM_JOB_ID}-a${SLURM_RESTART_COUNT:-0}.server"
  vllm serve "$MODEL" --tensor-parallel-size 4 --max-model-len 1664 --no-enable-prefix-caching > "$serverlog" 2>&1 &
  server=$!
  trap '\''kill "$server" 2>/dev/null || true; wait "$server" || true; rm -rf "$temp"'\'' EXIT
  deadline=$((SECONDS+1200))
  until curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; do
    kill -0 "$server" && (( SECONDS < deadline )) || { tail -30 "$serverlog"; exit 1; }
    sleep 3
  done
  python3 -m bench.serve.latency.run "$temp"
' || status=$?
python3 -m bench.serve.latency.report "$SLURM_JOB_ID" --attempt "$attempt"
exit "$status"
