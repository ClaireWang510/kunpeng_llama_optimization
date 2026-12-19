#!/bin/bash
# Reduced follow-up after the full 1k matrix: context scaling, decode concurrency, 16 threads.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores
PIN="taskset -c 0-15,24-39"

# 4k context (single context set: no redundant parallel fill)
$PIN timeout 1800 ./bin/exec_strategy_runner --lens 4096,4096,4096,4096 \
  --Ms 16,32,64,128 --strategies U_N,U_F,S_N,S_S \
  --threads 32 --reps 3 --warmup 1 --out-prefix results/e1/b4_L4k \
  --logits-dir results/e1/logits > logs/e1_b4_L4k.log 2>&1
echo "done e1 b4 L4k"

# 8k context
$PIN timeout 2400 ./bin/exec_strategy_runner --lens 8192,8192,8192,8192 \
  --Ms 16,64,128 --strategies U_N,U_F,S_S \
  --threads 32 --reps 2 --warmup 1 --out-prefix results/e1/b4_L8k \
  --logits-dir results/e1/logits > logs/e1_b4_L8k.log 2>&1
echo "done e1 b4 L8k"

# decode concurrency D=1 (B=2), D=4 (B=5), D=7 (B=8) at 1k
$PIN timeout 900 ./bin/exec_strategy_runner --lens 1024,1024 \
  --Ms 16,64,128 --strategies U_N,U_F,S_S --threads 32 --reps 3 --warmup 1 \
  --out-prefix results/e1/b2_L1k --logits-dir results/e1/logits > logs/e1_b2_L1k.log 2>&1
echo "done e1 b2 L1k"
$PIN timeout 900 ./bin/exec_strategy_runner --lens 1024,1024,1024,1024,1024 \
  --Ms 16,64,128 --strategies U_N,U_F,S_S --threads 32 --reps 3 --warmup 1 \
  --out-prefix results/e1/b5_L1k --logits-dir results/e1/logits > logs/e1_b5_L1k.log 2>&1
echo "done e1 b5 L1k"
$PIN timeout 900 ./bin/exec_strategy_runner --lens 1024,1024,1024,1024,1024,1024,1024,1024 \
  --Ms 16,64,128 --strategies U_N,U_F,S_S --threads 32 --reps 3 --warmup 1 \
  --out-prefix results/e1/b8_L1k --logits-dir results/e1/logits > logs/e1_b8_L1k.log 2>&1
echo "done e1 b8 L1k"

# 16 total threads
OMP_NUM_THREADS=16 taskset -c 0-15 timeout 900 ./bin/exec_strategy_runner \
  --lens 1024,1024,1024,1024 --Ms 16,64,128 --strategies U_N,U_F,S_S \
  --threads 16 --reps 3 --warmup 1 --out-prefix results/e1/b4_L1k_t16 \
  --logits-dir results/e1/logits > logs/e1_b4_L1k_t16.log 2>&1
echo "done e1 b4 L1k t16"
