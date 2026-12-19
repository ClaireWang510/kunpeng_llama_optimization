#!/bin/bash
# E1: single-forward 2x2 attribution (prefill kernel: native tiled vs fused Q1;
# decode kernel: fused GQA vs native tiled).
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores
PIN="taskset -c 0-15,24-39"
STATE=/data/home/2601213448/experiment/20261219_cpu_kv_next/results/states/state_16k_fa_on.bin
mkdir -p results/e1_2x2/logits logs

$PIN timeout 900 ./bin/exec_strategy_runner --state "$STATE" --lens 1024,1024,1024,1024 \
  --Ms 32,64,128,192 --strategies U_N,U_F,U_S,U_FN --threads 32 --reps 3 --warmup 1 \
  --spec-qt 1 --out-prefix results/e1_2x2/L1k --logits-dir results/e1_2x2/logits \
  > logs/e1_2x2_L1k.log 2>&1
echo "done e1_2x2 L1k"

$PIN timeout 1200 ./bin/exec_strategy_runner --state "$STATE" --lens 4096,4096,4096,4096 \
  --Ms 64,128,192 --strategies U_N,U_F,U_S,U_FN --threads 32 --reps 2 --warmup 1 \
  --spec-qt 1 --out-prefix results/e1_2x2/L4k --logits-dir results/e1_2x2/logits \
  > logs/e1_2x2_L4k.log 2>&1
echo "done e1_2x2 L4k"
