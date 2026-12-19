#!/usr/bin/env bash
# Apply the llama.cpp patch set and build llama-server.
# Usage: bash scripts/apply_patch_and_build.sh /path/to/llama.cpp
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA_DIR="${1:-${LLAMA_DIR:-$ROOT/../llama.cpp}}"
cd "$LLAMA_DIR"
git apply --check "$ROOT/patches/llama_cpp_working_tree_full.diff"
git apply "$ROOT/patches/llama_cpp_working_tree_full.diff"
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DLLAMA_BUILD_SERVER=ON
cmake --build build -j 8 --target llama-server
echo "Built: $LLAMA_DIR/build/bin/llama-server"
