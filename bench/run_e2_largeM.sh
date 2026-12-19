#!/bin/bash
# E2 follow-up: larger prefill chunks to look for a Fused-vs-Tiled crossover and context dependence.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores
PIN="taskset -c 0-15,24-39"
mkdir -p results/e2/logits_largeM logs

$PIN timeout 1800 ./bin/mixed_sweep --lens 1024,1024,1024,1024 \
  --Ms 192,256,384,512,768,1024 --methods 0,2,4 --threads 32 --reps 3 --warmup 1 \
  --out-prefix results/e2/b4_largeM --logits-dir results/e2/logits_largeM \
  > logs/e2_b4_largeM.log 2>&1
echo "done e2 largeM 1k"

$PIN timeout 2400 ./bin/mixed_sweep --lens 4096,4096,4096,4096 \
  --Ms 128,256,512,1024 --methods 0,2,4 --threads 32 --reps 3 --warmup 1 \
  --out-prefix results/e2/b4_L4k_largeM --logits-dir results/e2/logits_largeM \
  > logs/e2_b4_L4k_largeM.log 2>&1
echo "done e2 largeM 4k"
