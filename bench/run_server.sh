#!/bin/bash
# Real llama-server mixed load: old 16-token fused boundary vs extended path.
# Same binary; old boundary reproduced via GGML_FA_MULTI_MAX_N=16.
set -euo pipefail
cd "$(dirname "$0")/.."
LLAMA=/data/home/2601213448/llama.cpp/build/bin/llama-server
MODEL=/data/home/2601213448/models/Qwen3-4B-Q4_0.gguf
PORT=8098
OUT=results/server
LOG=logs/server
mkdir -p "$OUT" "$LOG"
export OMP_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores

stop_server() { pkill -f "llama-server.*--port $PORT" 2>/dev/null || true; }
trap stop_server EXIT

run_cfg() {
  local name="$1" cap="$2" budget="$3" nreps="$4"
  stop_server; sleep 1
  local trace="$OUT/trace_${name}.jsonl"; rm -f "$trace"
  local sargs=(--sched-trace)
  if [ "$budget" != "0" ]; then sargs+=(--sched-prefill-budget "$budget"); fi
  LLAMA_SCHED_TRACE_FILE="$trace" GGML_FA_MULTI_MAX_N="$cap" GGML_FA_DECODE_GQA=fused taskset -c 0-15,24-39 \
    timeout 900 "$LLAMA" -m "$MODEL" -c 8192 -np 4 --kv-unified -t 32 -b 2048 -ub 512 \
    --no-cache-prompt "${sargs[@]}" --host 127.0.0.1 --port "$PORT" \
    > "$LOG/${name}.log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 90); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then break; fi
    sleep 1
  done
  python3 bench/server_mixed_bench.py --base "http://127.0.0.1:$PORT" \
    --label "$name" --warm 3 --warm-kchars 2.2 --warm-predict 96 --ready-tokens 8 \
    --cold-kchars 4 --cold-predict 1 --reps "$nreps" \
    --out "$OUT/bench_${name}.json" > "$LOG/${name}_bench.log" 2>&1
  stop_server; wait "$pid" 2>/dev/null || true
  echo "done $name"
}

# Old implementation boundary (cap total batch N<=16) vs extended path, with a 128-token prefill budget
run_cfg cap16_budget128 16 128 2
run_cfg uncapped_budget128 0 128 2
# Default scheduler budget (whole prompt can join the batch)
run_cfg cap16_nobudget 16 0 1
run_cfg uncapped_nobudget 0 0 1
