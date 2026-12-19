#!/bin/bash
# E1: CPU mixed prefill/decode execution strategy comparison.
# Unified vs sequential-split vs parallel two-context, Native vs Fused/Specialized.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores
PIN="taskset -c 0-15,24-39"
mkdir -p results/e1/logits logs

$PIN timeout 1800 ./bin/exec_strategy_runner --lens 1024,1024,1024,1024 \
  --Ms 8,16,32,64,128,256 --strategies U_N,U_F,S_N,S_S,P_N,P_F \
  --threads 32 --reps 5 --warmup 1 --out-prefix results/e1/b4_L1k \
  --logits-dir results/e1/logits > logs/e1_b4_L1k.log 2>&1
echo "done e1 b4 L1k"

$PIN timeout 2400 ./bin/exec_strategy_runner --lens 4096,4096,4096,4096 \
  --Ms 16,32,64,128 --strategies U_N,U_F,S_N,S_S,P_N,P_F \
  --threads 32 --reps 3 --warmup 1 --out-prefix results/e1/b4_L4k \
  --logits-dir results/e1/logits > logs/e1_b4_L4k.log 2>&1
echo "done e1 b4 L4k"

# 16k uses one context set: U_N/U_F/S_N/S_S (parallel contexts duplicate a 64k-token fill)
$PIN timeout 3000 ./bin/exec_strategy_runner --lens 16384,16384,16384,16384 \
  --Ms 16,64,128 --strategies U_N,U_F,S_N,S_S \
  --threads 32 --reps 3 --warmup 1 --out-prefix results/e1/b4_L16k \
  --logits-dir results/e1/logits > logs/e1_b4_L16k.log 2>&1
echo "done e1 b4 L16k"

$PIN timeout 1800 ./bin/exec_strategy_runner --lens 1024,1024,1024,1024,1024,1024,1024,1024 \
  --Ms 8,16,32,64,128 --strategies U_N,U_F,S_N,S_S,P_N,P_F \
  --threads 32 --reps 3 --warmup 1 --out-prefix results/e1/b8_L1k \
  --logits-dir results/e1/logits > logs/e1_b8_L1k.log 2>&1
echo "done e1 b8 L1k"

# decode concurrency D=1 (B=2 total) and D=4 (B=5 total) at 1k
$PIN timeout 1200 ./bin/exec_strategy_runner --lens 1024,1024 \
  --Ms 8,16,32,64,128 --strategies U_N,U_F,S_N,S_S,P_N,P_F \
  --threads 32 --reps 3 --warmup 1 --out-prefix results/e1/b2_L1k \
  --logits-dir results/e1/logits > logs/e1_b2_L1k.log 2>&1
echo "done e1 b2 L1k"

$PIN timeout 1200 ./bin/exec_strategy_runner --lens 1024,1024,1024,1024,1024 \
  --Ms 8,16,32,64,128 --strategies U_N,U_F,S_N,S_S,P_N,P_F \
  --threads 32 --reps 3 --warmup 1 --out-prefix results/e1/b5_L1k \
  --logits-dir results/e1/logits > logs/e1_b5_L1k.log 2>&1
echo "done e1 b5 L1k"

OMP_NUM_THREADS=16 taskset -c 0-15 timeout 1200 ./bin/exec_strategy_runner \
  --lens 1024,1024,1024,1024 --Ms 16,32,64,128 \
  --strategies U_N,U_F,S_N,S_S,P_N,P_F --threads 16 --reps 3 --warmup 1 \
  --out-prefix results/e1/b4_L1k_t16 --logits-dir results/e1/logits \
  > logs/e1_b4_L1k_t16.log 2>&1
echo "done e1 b4 L1k t16"
