#!/bin/bash
# bench/submit.sh train MODEL LEVER NODES [EP]
# bench/submit.sh serve HF_MODEL LEVER [GPUS]
# bench/submit.sh sweep HF_MODEL ["LEVER LEVER ..."] [TIME]   (SMOKE=1: short check on debug)
cd "$(dirname "$0")/.."
case $1 in
  train) MODEL=$2 LEVER=$3 EP=$5 sbatch -N ${4:-1} --job-name=t-$2-$3-n${4:-1} --export=ALL bench/train/train.sbatch ;;
  serve) SMODEL=$2 LEVER=$3 GPUS=${4:-4} sbatch --job-name=s-${2##*/}-$3 --export=ALL bench/serve/serve.sbatch ;;
  sweep) SMODEL=$2 LEVERS=$3 sbatch -N ${NODES:-1} --job-name=sw-${2##*/} ${4:+--time=$4} ${SMOKE:+--partition=debug --time=00:20:00} --export=ALL bench/serve/sweep.sbatch ;;
  *) sed -n 2,4p "$0" ;;
esac
