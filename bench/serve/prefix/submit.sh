#!/bin/bash
set -eu
cd "$(dirname "$0")/../../.."
case ${1:-} in
  qwen) MODEL=Qwen/Qwen3-30B-A3B ;;
  mixtral) MODEL=mistralai/Mixtral-8x7B-v0.1 ;;
  *) echo "usage: bash bench/serve/prefix/submit.sh qwen|mixtral smoke|full" >&2; exit 2 ;;
esac
MODE=${2:-}
case $MODE in
  smoke) partition=debug; wall=00:30:00 ;;
  full) partition=normal; wall=01:00:00 ;;
  *) echo 'choose smoke or full' >&2; exit 2 ;;
esac
source env/containers.sh
mkdir -p "$SQ/data" results/logs
TEXT=$SQ/data/war_and_peace.txt
if [ ! -s "$TEXT" ]; then
  temp=$(mktemp "$TEXT.XXXXXX")
  trap 'rm -f "$temp"' EXIT
  for url in https://www.gutenberg.org/files/2600/2600-0.txt https://gutenberg.pglaf.org/2/6/0/2600/2600-0.txt; do
    if curl -fsSL --max-time 120 "$url" -o "$temp" && [ "$(wc -c < "$temp")" -gt 3000000 ]; then
      mv "$temp" "$TEXT"
      break
    fi
  done
fi
[ -s "$TEXT" ] || { echo "Missing corpus: $TEXT" >&2; exit 1; }
export MODEL MODE TEXT
sbatch --parsable --partition="$partition" --time="$wall" --array=0-3%1 bench/serve/prefix/run.sbatch
