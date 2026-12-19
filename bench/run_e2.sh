#!/bin/bash
# E2: remove the artificial neq1<=16 fast-path boundary, scan fine shapes, and
# reproduce the old cliff with GGML_FA_MULTI_MAX_N=16 for a controlled comparison.
set -euo pipefail
cd "$(dirname "$0")/.."
PIN="taskset -c 0-15,24-39"
export OMP_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores
mkdir -p results/e2/logits_b4 results/e2/logits_b8 results/e2/logits_mix logs

# B=4, equal 1k contexts, dense vs fused vs fused-compatible; fine shape scan 14..128
$PIN timeout 1800 ./bin/mixed_sweep --lens 1024,1024,1024,1024 \
  --Ms 14,15,16,17,18,19,20,24,32,48,64,96,128 --methods 0,2,4 \
  --threads 32 --reps 5 --warmup 1 --out-prefix results/e2/b4 \
  --logits-dir results/e2/logits_b4 > logs/e2_b4.log 2>&1
echo "done e2 b4"

# Controlled reproduction of the previous implementation boundary (cap total N <= 16)
GGML_FA_MULTI_MAX_N=16 $PIN timeout 900 ./bin/mixed_sweep --lens 1024,1024,1024,1024 \
  --Ms 8,12,13,14,15,16,17,18,24,32 --methods 0,2 \
  --threads 32 --reps 3 --warmup 1 --out-prefix results/e2/b4_cap16 \
  > logs/e2_b4_cap16.log 2>&1
echo "done e2 b4 cap16"

# B=8, equal 1k contexts
$PIN timeout 1800 ./bin/mixed_sweep --lens 1024,1024,1024,1024,1024,1024,1024,1024 \
  --Ms 1,4,8,9,10,12,15,16,17,24,32,64 --methods 0,2,4 \
  --threads 32 --reps 5 --warmup 1 --out-prefix results/e2/b8 \
  --logits-dir results/e2/logits_b8 > logs/e2_b8.log 2>&1
echo "done e2 b8"

# Mixed long/short contexts (B=4: 1k, 2k, 8k, 16k), prefill M on the shortest sequence
$PIN timeout 2400 ./bin/mixed_sweep --lens 1024,2048,8192,16384 \
  --Ms 15,16,17,32,64,128 --methods 0,2,4 \
  --threads 32 --reps 3 --warmup 1 --out-prefix results/e2/mixlong \
  --logits-dir results/e2/logits_mix > logs/e2_mixlong.log 2>&1
echo "done e2 mixlong"

# 16-thread thread scaling spot check
OMP_NUM_THREADS=16 taskset -c 0-15 timeout 900 ./bin/mixed_sweep \
  --lens 1024,1024,1024,1024 --Ms 15,16,17,32,64 --methods 0,2 \
  --threads 16 --reps 3 --warmup 1 --out-prefix results/e2/b4_t16 \
  --logits-dir results/e2/logits_b4 > logs/e2_b4_t16.log 2>&1
echo "done e2 t16"
