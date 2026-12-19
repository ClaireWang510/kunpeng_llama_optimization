#!/bin/bash
# E2: U_N/U_F/U_S attention time (per-op profile) + process-wide PMU in mixed histories A-D.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores GGML_OP_PROFILE=1
PIN="taskset -c 0-15,24-39"
STATE=/data/home/2601213448/experiment/20261219_cpu_kv_next/results/states/state_16k_fa_on.bin
mkdir -p results/p2_pmu/profiles results/p2_pmu/logits logs

for spec in \
  "A|1024,1024,1024,1024" \
  "B|1024,16384,16384,16384" \
  "C|16384,1024,1024,1024" \
  "D|16384,16384,16384,16384"; do
  name="${spec%%|*}"; lens="${spec#*|}"
  $PIN timeout 1200 ./bin/exec_strategy_runner --state "$STATE" --lens "$lens" \
    --Ms 128 --strategies U_N,U_F,U_S --threads 32 --reps 2 --warmup 1 \
    --pmu --profile-dir results/p2_pmu/profiles \
    --out-prefix "results/p2_pmu/${name}" --logits-dir results/p2_pmu/logits \
    > "logs/p2_pmu_${name}.log" 2>&1
  echo "done p2_pmu $name"
done
