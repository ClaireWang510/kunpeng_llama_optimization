# Patch notes

`llama_cpp_working_tree_full.diff` is the complete working-tree diff of
`/data/home/2601213448/llama.cpp` at the end of this round (base commit
`44d5087`), including earlier scheduler/profiling changes that were already
present before this round.

The changes added in this round are confined to
`ggml/src/ggml-cpu/ops.cpp` in
`ggml_compute_forward_flash_attn_ext_f16_decode_multi_fused` and the
`multi_fused_ok` gate:

1. `multi_fused` now accepts `kv_rows` (`dst->src[5]`) as an indirect K/V row
   index list and iterates over `kv_rows->ne[0]` columns; this makes the fused
   multi-token path correct for unified mixed-length caches.
2. Per-query-token mask row indexing uses `(iq1 % mask->ne[1])`.
3. The hard-coded `neq1 <= 16` gate is removed. The old boundary can be
   reproduced at runtime with `GGML_FA_MULTI_MAX_N=16` (0/unset = unlimited)
   for controlled A/B comparisons on the same binary.
4. The `multi_fused_ok` guard requires single-slice `kv_rows`
   (`kv_rows->ne[1] == 1`) and a mask whose query dimension equals `neq1`.


## Round 2 additions

- `ggml/src/ggml-cpu/ops.cpp`:
  - `ggml_cpu_set_fa_specialized(mode, n_prefill, q_tile)` experimental hook;
  - 2D HeadTile x QueryTile fused block (`ggml_fa_decode_fused_block_2d_g4_f16<QT>`);
  - single-forward phase-aware specialization (`ggml_compute_forward_flash_attn_ext_f16_decode_specialized`):
    modes 1/2 use 2D fused prefill (U_SQ/U_SPQ), modes 3/4 use native tiled prefill
    plus fused decode in the same forward (U_S/U_SP);
  - `multi_fused_max_n` initialization made thread-safe via function-local static lambda.
- `tools/server/server-context.cpp`: `[AGENTSTEP]` per-step trace logging
  (prompt/decode token counts, batch tokens, ubatch config, FA path counts).


## Round 3 additions

- `ggml/src/ggml-cpu/ops.cpp`:
  - `ggml_cpu_set_fa_specialized_order(decode_first)` supports server batch ordering
    (decode tokens prefix + prompt tokens suffix);
  - mode 5 (`U_FN`): fused/2D prefill + native-tiled decode in one forward for the
    2x2 single-forward kernel attribution experiment.
- `tools/server/server-context.cpp`: `GGML_FA_SPECIALIZED=us|usp|ufn` enables the
  per-sub-batch phase-aware specialized FA path, detecting prompt/decode token
  counts and order from batch `is_prompt` flags.


## Round 4 additions

- `ggml/src/ggml-cpu/ops.cpp`:
  - mode 3/4 decode subphase now splits the KV dimension across threads
    (`Sdec = clamp(nth / Dcnt, 1, 16)`) with wdata partials + online-softmax merge;
  - mode 3/4 generalized to GQA ratio 1..8 via `ggml_fa_make_groups` (4/2/1 subgroups);
  - `multi_fused_ok` gate allows rk<=8 for mode 3/4 while keeping rk<=4 for the
    original multi_fused path.


## Round 5 additions

- `ops.cpp`:
  - default decode KV split `Sdec = min(nth / Dcnt, 4)` (env `GGML_FA_SPEC_SDEC` overrides);
  - specialized compat precision support (`g_fa_fused_precision == 2`) for numerical attribution;
  - global specialized call counter (`ggml_cpu_fa_spec_get_calls/reset_calls`);
  - per-phase timing counters for specialized path (`ggml_cpu_fa_spec_phase_times/reset_phase_times`).
- `server-context.cpp`: `[AGENTSTEP]` now logs `spec=<spec_calls>` confirming per-layer U_S hits.
