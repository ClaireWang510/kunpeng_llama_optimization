#!/bin/bash
# P2/P1 fine scan: U_F vs U_S (single-forward native-tiled prefill + fused decode) across M and context.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores
PIN="taskset -c 0-15,24-39"
mkdir -p results/p2/logits logs

$PIN timeout 2400 ./bin/exec_strategy_runner --lens 1024,1024,1024,1024 \
  --Ms 32,48,64,80,96,112,128,160,192,256,384 \
  --strategies U_N,U_F,U_S,U_SP,S_S --threads 32 --reps 3 --warmup 1 \
  --out-prefix results/p2/b4_L1k --logits-dir results/p2/logits \
  > logs/p2_b4_L1k.log 2>&1
echo "done p2 b4 1k"

$PIN timeout 2400 ./bin/exec_strategy_runner --lens 4096,4096,4096,4096 \
  --Ms 32,64,96,128,160,192,256 \
  --strategies U_N,U_F,U_S,S_S --threads 32 --reps 3 --warmup 1 \
  --out-prefix results/p2/b4_L4k --logits-dir results/p2/logits \
  > logs/p2_b4_L4k.log 2>&1
echo "done p2 b4 4k"
