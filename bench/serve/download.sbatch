#!/bin/bash
#SBATCH --account=lsaiews26
#SBATCH --nodes=1
#SBATCH --time=01:30:00
#SBATCH --partition=debug
#SBATCH --output=results/logs/download-%j.log
# Download a Hugging Face checkpoint into $HF_HOME on scratch before serving it (resumes a partial download).
# sbatch bench/serve/download.sbatch Qwen/Qwen3-235B-A22B-FP8
cd "$SLURM_SUBMIT_DIR"
source env/containers.sh
echo "$(date +%T) download $1"
srun --environment=vllm python3 -c "
import sys, time; from huggingface_hub import snapshot_download
t = time.time(); p = snapshot_download(sys.argv[1], max_workers=16)
print(p, '%.0f s' % (time.time() - t))" "$1" || exit 1
du -sh $HF_HOME/hub/models--${1//\//--} 2> /dev/null
echo "$(date +%T) done"
