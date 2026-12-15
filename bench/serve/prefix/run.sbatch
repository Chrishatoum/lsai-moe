#!/bin/bash
#SBATCH --account=lsaiews26
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --output=results/logs/prefix-%A_%a.log
set -eu
cd "$SLURM_SUBMIT_DIR"
touch "results/logs/prefix-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}-a${SLURM_RESTART_COUNT:-0}-start"
srun --environment=vllm /bin/bash -ec '
  temp=$(mktemp -d)
  trap '\''rm -rf "$temp"'\'' EXIT
  if ! python3 -c "import pandas" 2>/dev/null; then
    python3 -m pip install -q --no-deps --target "$temp/lib" "pandas<3" python-dateutil pytz tzdata six
    export PYTHONPATH="$temp/lib${PYTHONPATH:+:$PYTHONPATH}"
  fi
  python3 bench/serve/prefix/run.py "$temp"
'
