set -eu
cd "$SLURM_SUBMIT_DIR"
source env/containers.sh
export TEXT="$SQ/data/war_and_peace.txt"
test -s "$TEXT"
srun --ntasks=1 --gpus-per-task="$1" --environment="${VLLM_ENV:-vllm}" /bin/bash -ec '
  cd "$SLURM_SUBMIT_DIR"
  temp=$(mktemp -d)
  trap '\''rm -rf "$temp"'\'' EXIT
  if ! python3 -c "import pandas" 2>/dev/null; then
    python3 -m pip install -q --no-deps --target "$temp/lib" "pandas<3" python-dateutil pytz tzdata six
    export PYTHONPATH="$temp/lib${PYTHONPATH:+:$PYTHONPATH}"
  fi
  python3 -u -m bench.serve.tp.fp8 "$1" "$SLURM_JOB_ID" --attempt "${SLURM_RESTART_COUNT:-0}" --run "$temp"
' bash "$1"
