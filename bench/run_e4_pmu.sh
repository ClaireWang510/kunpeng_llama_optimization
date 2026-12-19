#!/bin/bash
# E4: real-engine per-depth PMU counters for Native vs Fused decode.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/e4 logs
export OMP_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores
taskset -c 0-15,24-39 timeout 1800 ./bin/pmu_sweep \
  --state /data/home/2601213448/experiment/20261219_cpu_kv_next/results/states/state_32k_fa_on.bin \
  --depths 32768,24576,16384,12288,8192,4096,1024 --methods 0,2 --threads 32 \
  --reps 3 --decode-tokens 8 --out results/e4/pmu_engine_t32.jsonl \
  > logs/e4_pmu_t32.log 2>&1
echo "done e4 t32"
OMP_NUM_THREADS=16 taskset -c 0-15 timeout 1200 ./bin/pmu_sweep \
  --state /data/home/2601213448/experiment/20261219_cpu_kv_next/results/states/state_32k_fa_on.bin \
  --depths 32768,16384,8192,4096,1024 --methods 0,2 --threads 16 \
  --reps 3 --decode-tokens 8 --out results/e4/pmu_engine_t16.jsonl \
  > logs/e4_pmu_t16.log 2>&1
echo "done e4 t16"
