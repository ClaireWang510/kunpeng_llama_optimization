# CPU Phase-Aware Attention for Mixed Prefill/Decode

This repository contains the code, patches, lightweight result records, and
stage report for a study on CPU attention data reuse and phase-aware execution
for mixed prefill/decode LLM serving (Kunpeng 920, Qwen3-4B / Qwen2.5-7B,
llama.cpp `44d5087`).

## Highlights

- Unified CPU Flash-Attention fast path for mixed prefill/decode batches:
  supports unified `kv_rows`, multi-sequence mixed lengths, GQA ratio 1–8,
  removes the artificial 16-token fast-path limit.
- Single-forward phase-aware attention (`U_S` / `U_SP`): prefill tokens use
  native tiled attention (query-token reuse); decode tokens use fused GQA
  (head reuse, with KV-dimension split), sharing QKV projections and FFN.
- 2×2 single-forward kernel attribution (`U_N`, `U_S`, `U_F`, `U_FN`) separating
  token-reuse and head-reuse gains.
- Process-wide ARM PMU profiling in the real engine: runtime is nearly linear in
  LLC miss reads (`R²≈0.9997` at 32 threads); 8k–16k degradation is consistent
  with cache/bandwidth saturation.
- Real llama-server evaluation with corrected decode-ready synchronization,
  per-step `[AGENTSTEP]` trace, and full ITL/SLO statistics.

## Repository Layout

```text
.
├── README.md
├── STAGE_REPORT.md                 # Consolidated stage report (Chinese)
├── REPORT.md / ROUND2_*.md / ...   # Round-by-round detailed reports
├── patches/
│   ├── 0001_cpu_fa_kernels_and_profiling.patch
│   ├── 0002_server_scheduler_and_phase_trace.patch
│   ├── llama_cpp_working_tree_full.diff
│   └── README.md
├── bench/                          # C++ benchmarks, Python clients/analyzers, run scripts
├── results/                        # Lightweight metadata/summaries (no large logits or states)
└── scripts/
    ├── apply_patch_and_build.sh
    └── build_bench.sh
```

## Quick Start (Reproduce)

Requirements: aarch64 Kunpeng 920 (ARMv8 NEON), GCC 12+, CMake, OpenMP,
llama.cpp source at commit `44d5087`.

```bash
# 1) Clone and patch llama.cpp
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
cd llama.cpp
git checkout 44d5087
git apply --check ../patches/llama_cpp_working_tree_full.diff
git apply ../patches/llama_cpp_working_tree_full.diff
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
      -DGGML_OPENMP=ON -DLLAMA_BUILD_SERVER=ON
cmake --build build -j 8 --target llama-server
cd ..

# 2) Build benchmark binaries against the patched build
LLAMA_DIR=$PWD/llama.cpp bash scripts/build_bench.sh

# 3) Example: 2x2 single-forward attribution (needs a 16k KV state file)
#    See bench/run_e1_2x2.sh for exact paths/flags.
```

The original experiment scripts assume model/state paths under
`/data/home/2601213448/models` and
`.../20261219_cpu_kv_next/results/states`; adjust `MODEL`/`STATE` variables
for other environments.

## Key Experimental Results (Summary)

- Removing the 16-token boundary eliminates the artificial cliff
  (N=16→17: Fused `11.91→20.39 ms/tok` old vs no cliff after removal).
- 2×2 single-forward attribution at L=4k, M=128: prefill token reuse
  `U_F→U_S` = `23.51→12.03 ms/tok` (1.95×); decode head reuse `U_FN→U_F` =
  `30.57→23.51 ms/tok` (1.30×).
- Mixed-history A–D (M=128): U_S/U_F ratio ranges from `1.16×` (long decode
  history, short prefill) to `0.29×` (long prefill history), showing optimal
  execution depends on phase KV history, not only batch size.
- Real server (budget=128, decode-ready sync): U_S vs U_F cold TTFT
  `6754→6009 ms` (-11.0%), ITL p95 `827→760 ms` (-8.2%), ITL p99
  `1028→847 ms` (-17.6%), max gap `1101→880 ms` (-20%), while SLO400
  pass rate remains 0/6 (scheduling-level problem remains).
- Qwen2.5-7B GQA ratio=7: U_S hits all 28 layers; L=512 improves 1.10–1.18×;
  L=4K improves 1.64–2.28×; L=16K improves 2.32–3.61×. Numerical attribution:
  prefill logits are bit-identical to Native; decode differences are FP reduction
  order (default Sdec=4 Top-1 100%, KL mean 0.0026).
- B-scenario Sdec scan: Sdec=4–8 reduces Decode phase 540→318–356 ms and
  U_S/U_F gap from ~16% to ~4%; remaining gap is dominated by prefill tiled phase/barrier.
- Layered SWE-agent replay (15 turns, up to 7K context): U_S reduces ITL p95
  1932→1477 ms (-23.5%) and max gap 3431→1784 ms (-48%).

See `STAGE_REPORT.md` for full tables, mechanism analysis, negative results,
and open issues.

## Notes / Limitations

- The phase-aware split is currently an experimental prototype controlled by
  `GGML_FA_SPECIALIZED=us|usp|ufn` and `GGML_FA_DECODE_GQA=fused`; phase
  metadata is still passed via process-global hooks.
- `LL_miss_rd`-based traffic estimates are calibrated approximations; direct
  hisi uncore DRAM/L3C counters still need integration.
- Server/SWE-agent replay sample counts are exploratory (reps=1–2); large logits
  and KV state files are intentionally not included in this release package.
