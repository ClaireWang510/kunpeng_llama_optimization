#!/bin/bash
# P1 mixed-history scenarios A-D across phases, using the saved 16k KV state to avoid slow refill.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores
PIN="taskset -c 0-15,24-39"
STATE=/data/home/2601213448/experiment/20261219_cpu_kv_next/results/states/state_16k_fa_on.bin
mkdir -p results/mixedhist/logits logs

for spec in \
  "A|1024,1024,1024,1024" \
  "B|1024,16384,16384,16384" \
  "C|16384,1024,1024,1024" \
  "D|16384,16384,16384,16384"; do
  name="${spec%%|*}"; lens="${spec#*|}"
  $PIN timeout 900 ./bin/exec_strategy_runner --state "$STATE" --lens "$lens" \
    --Ms 64,128,192 --strategies U_N,U_F,U_S --threads 32 --reps 2 --warmup 1 \
    --out-prefix "results/mixedhist/${name}" --logits-dir results/mixedhist/logits \
    > "logs/mixedhist_${name}.log" 2>&1
  echo "done mixedhist $name"
done
