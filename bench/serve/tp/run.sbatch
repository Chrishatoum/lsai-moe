#!/bin/bash
#SBATCH --account=lsaiews26
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --time=01:30:00
#SBATCH --output=results/logs/tp-%j.log
set -eu
cd "$SLURM_SUBMIT_DIR"
source env/containers.sh
export TEXT="$SQ/data/war_and_peace.txt"
test -s "$TEXT"
attempt=${SLURM_RESTART_COUNT:-0}
status=0
for model in qwen mixtral; do
  for tp in 2 1; do
    log="results/logs/tp-${SLURM_JOB_ID}-a${attempt}-$model-$tp.log"
    srun --ntasks=1 --gpus-per-task="$tp" --environment="${VLLM_ENV:-vllm}" /bin/bash -ec '
      cd "$SLURM_SUBMIT_DIR"
      temp=$(mktemp -d)
      trap '\''rm -rf "$temp"'\'' EXIT
      if ! python3 -c "import pandas" 2>/dev/null; then
        python3 -m pip install -q --no-deps --target "$temp/lib" "pandas<3" python-dateutil pytz tzdata six
        export PYTHONPATH="$temp/lib${PYTHONPATH:+:$PYTHONPATH}"
      fi
      python3 -m bench.serve.tp.run "$temp" "$1" "$2"
    ' bash "$model" "$tp" > "$log" 2>&1 || status=1
  done
done
python3 -m bench.serve.tp.report "$SLURM_JOB_ID" --attempt "$attempt"
exit "$status"
