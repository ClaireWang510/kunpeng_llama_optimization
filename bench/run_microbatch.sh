#!/bin/bash
# P0 microbatch boundary check: same kernel comparison with explicit -ub/-b settings.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores
PIN="taskset -c 0-15,24-39"
mkdir -p results/microbatch logs

$PIN timeout 1800 ./bin/mixed_sweep --lens 1024,1024,1024,1024 \
  --Ms 192,256,384,512,768,1024 --methods 0,2 --threads 32 --reps 2 --warmup 1 \
  --ubatch 2048 --batch 4096 --out-prefix results/microbatch/ub2048 \
  > logs/microbatch_ub2048.log 2>&1
echo "done ub2048"

$PIN timeout 1800 ./bin/mixed_sweep --lens 1024,1024,1024,1024 \
  --Ms 96,128,192,256,384,512,768,1024 --methods 0,2 --threads 32 --reps 2 --warmup 1 \
  --ubatch 512 --batch 4096 --out-prefix results/microbatch/ub512 \
  > logs/microbatch_ub512.log 2>&1
echo "done ub512"

$PIN timeout 1200 ./bin/mixed_sweep --lens 1024,1024,1024,1024 \
  --Ms 48,64,96,128,192,256 --methods 0,2 --threads 32 --reps 2 --warmup 1 \
  --ubatch 128 --batch 4096 --out-prefix results/microbatch/ub128 \
  > logs/microbatch_ub128.log 2>&1
echo "done ub128"
