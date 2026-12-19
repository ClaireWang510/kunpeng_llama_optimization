#!/bin/bash
# E4: SWE-agent continuous multi-round replay on real llama-server (U_F vs U_S).
set -euo pipefail
cd "$(dirname "$0")/.."
LLAMA=/data/home/2601213448/llama.cpp/build/bin/llama-server
MODEL=/data/home/2601213448/models/Qwen3-4B-Q4_0.gguf
REPLAY=/data/home/2601213448/experiment/20261128_agent_serving_repro/llamacpp_sched/bench/replay_real_trace_llamacpp.py
TRACE=results/swe_replay/trace_swe4.jsonl
PORT=8100
OUT=results/swe_replay
LOG=logs/swe_replay
mkdir -p "$OUT" "$LOG"
export OMP_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores
stop_server() { pkill -x llama-server 2>/dev/null || true; }
trap stop_server EXIT

run_cfg() {
  local name="$1" spec="$2" nreps="$3"
  for r in $(seq 1 "$nreps"); do
    stop_server; sleep 1
    local trace="$OUT/req_${name}_r${r}.jsonl"; rm -f "$trace"
    LLAMA_SCHED_TRACE_FILE="$trace" GGML_FA_MULTI_MAX_N=0 GGML_FA_DECODE_GQA=fused \
      GGML_FA_SPECIALIZED="$spec" taskset -c 0-15,24-39 timeout 1200 \
      "$LLAMA" -m "$MODEL" -c 32768 -np 4 --kv-unified -t 32 -b 2048 -ub 512 \
      --sched-trace --sched-prefill-budget 128 --host 127.0.0.1 --port "$PORT" \
      > "$LOG/${name}_r${r}.log" 2>&1 &
    local pid=$!
    for _ in $(seq 1 90); do
      if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then break; fi
      sleep 1
    done
    python3 "$REPLAY" --trace "$TRACE" --base "http://127.0.0.1:$PORT" \
      --sessions 2 --max-turns 2 --gen-tokens 8 --target-context 4096 \
      --wait-scale 1.0 --slo-ttft 10.0 --slo-gap 0.4 --label "${name}_r${r}" \
      --out "$OUT/${name}_r${r}.json" > "$LOG/${name}_r${r}_client.log" 2>&1
    stop_server; wait "$pid" 2>/dev/null || true
    echo "done $name r$r"
  done
}

run_cfg fused "" 1
run_cfg us us 1
