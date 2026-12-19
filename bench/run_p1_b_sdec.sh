#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores
STATE=/data/home/2601213448/experiment/20261219_cpu_kv_next/results/states/state_16k_fa_on.bin
PIN="taskset -c 0-15,24-39"
mkdir -p results/p1_b_sdec logs
for sd in 1 2 4 8 10; do
  GGML_FA_SPEC_SDEC=$sd $PIN timeout 500 ./bin/exec_strategy_runner --state "$STATE" \
    --lens 1024,16384,16384,16384 --Ms 128 --strategies U_F,U_S --threads 32 \
    --reps 2 --warmup 1 --out-prefix results/p1_b_sdec/sdec$sd \
    > logs/p1_b_sdec_$sd.log 2>&1
  echo "done sdec=$sd"
done
