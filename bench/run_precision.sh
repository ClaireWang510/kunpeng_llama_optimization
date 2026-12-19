#!/bin/bash
# Whole-model teacher-forcing precision sanity check on the extended build.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/precision logs
PR=/data/home/2601213448/experiment/20261218_review_followup/bin/precision_runner
if [ -f /tmp/opencode/corpus.txt ]; then TEXT=/tmp/opencode/corpus.txt; else
  cat /data/home/2601213448/FINDINGS.md /data/home/2601213448/FINDINGS_LONGCTX.md /data/home/2601213448/README.md > /tmp/opencode/corpus.txt
  TEXT=/tmp/opencode/corpus.txt
fi
export OMP_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores
taskset -c 0-15,24-39 timeout 1200 "$PR" \
  --model /data/home/2601213448/models/Qwen3-4B-Q4_0.gguf --text "$TEXT" \
  --tokens 400 --threads 32 --methods 0,2,4 --out results/precision/qwen3_4b_N400.csv \
  > logs/precision_4b.log 2>&1
echo "done precision"
