#!/usr/bin/env bash
# Compile C++ benchmark binaries against a patched llama.cpp build.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA_DIR="${LLAMA_DIR:-$ROOT/../llama.cpp}"
OUT="${BIN_DIR:-$ROOT/bin}"
mkdir -p "$OUT"
CXX=${CXX:-g++}
FLAGS="-O3 -march=native -std=c++17 -I$LLAMA_DIR/include -I$LLAMA_DIR/ggml/include"
LIBS="-L$LLAMA_DIR/build/bin -lllama -lggml -lggml-cpu -lggml-base -Wl,-rpath,$LLAMA_DIR/build/bin -pthread"
for src in mixed_sweep exec_strategy_runner pmu_sweep; do
  echo "Building $src..."
  $CXX $FLAGS "$ROOT/bench/$src.cpp" $LIBS -o "$OUT/$src"
done
echo "Building reuse_tile_microbench..."
$CXX $FLAGS -fopenmp "$ROOT/bench/reuse_tile_microbench.cpp" -o "$OUT/reuse_tile_microbench"
echo "Binaries in $OUT"
