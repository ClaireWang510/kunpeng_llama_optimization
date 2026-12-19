#!/bin/bash
# P1: 7B (G=7) long-context performance after generating a 16k KV state once.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores
PIN="taskset -c 0-15,24-39"
MODEL=/data/home/2601213448/models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
STATE=results/e7/state_7b_16k.bin
mkdir -p results/e7 logs

if [ ! -f "$STATE" ]; then
  $PIN timeout 1800 ../20261219_cpu_kv_next/bin/profile_runner \
    --model "$MODEL" --ctx 32768 --threads 32 --depths 16384 --decode-tokens 0 \
    --state-save "$STATE" --state-save-depth 16384 --out-prefix results/e7/fill7b \
    > logs/fill7b.log 2>&1
  echo "done fill 7b state"
fi

$PIN timeout 1200 ./bin/exec_strategy_runner --model "$MODEL" --state "$STATE" \
  --lens 4096,4096,4096,4096 --Ms 64,128 --strategies U_N,U_S \
  --threads 32 --reps 2 --warmup 1 --out-prefix results/e7/qwen25_7b_L4k \
  > logs/p1_7b_L4k.log 2>&1
echo "done 7b L4k"

$PIN timeout 1800 ./bin/exec_strategy_runner --model "$MODEL" --state "$STATE" \
  --lens 16384,16384,16384,16384 --Ms 64,128 --strategies U_N,U_S \
  --threads 32 --reps 2 --warmup 1 --out-prefix results/e7/qwen25_7b_L16k \
  > logs/p1_7b_L16k.log 2>&1
echo "done 7b L16k"
