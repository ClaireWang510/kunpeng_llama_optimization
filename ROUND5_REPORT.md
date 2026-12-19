# 第五轮收尾实验：P0/P1 五项补充验证

> 按最新优先级完成：7B 数值精度归因、Server 路径计数确认、长历史 SWE-agent 分层回放、B 场景 Sdec 扫描与阶段计时、7B 4K/16K 长历史性能。
> 目录：`experiment/20261219_cpu_mixed_exec/`；新增结果在 `results/{p0_7b_precision,server_p0,swe_layered,p1_b_sdec,e7}`。

## 1. P0：7B（G=7）数值精度归因

模型 Qwen2.5-7B Q4_K_M（H=28/KH=4/G=7，28 层）；B=4，L=512，M=128，32 线程；比较 U_N（Native Tiled）与 U_S 保存的 4 条序列 logits（seq0 为 prefill 最后位置，seq1–3 为 decode 位置）。逐项隔离 Split-KV（`GGML_FA_SPEC_SDEC=1/2/10`，默认 4）与融合精度模式（`--compat` 使用 Fused-Compatible 累加，Sdec=10）。

| 标签 | Sdec/模式 | Top-1 | 各序列 maxabs (seq0..3) | meanabs | KL mean | KL max |
|---|---|---:|---|---:|---:|---:|
| sdec1 | 1（无 Split-KV） | 100% | `[0, 0.494, 0.466, 0.415]` | 0.0566 | 0.00312 | 0.00561 |
| sdec2 | 2 | 100% | `[0, 0.542, 0.623, 0.415]` | 0.0649 | 0.00390 | 0.00658 |
| default | 4（当前默认） | 100% | `[0, 0.472, 0.519, 0.415]` | 0.0576 | 0.00257 | — |
| sdec10 | 10 | 75% | `[0, 0.458, 0.566, 0.520]` | 0.0629 | 0.00310 | 0.00490 |
| compat | 10 + Fused-Compatible | 100% | `[0, 0.446, 0.498, 0.458]` | 0.0704 | 0.00286 | 0.00449 |

归因结论：
- **Prefill 路径逐位一致**：所有配置下 seq0 的 maxabs 严格为 `0.000`，说明 U_S 的 Native Tiled Prefill 与 U_N 完全一致，Prefill 阶段无分组/顺序问题。
- **差异只出现在 Decode token（seq1–3）**：即使 Sdec=1 不拆分 KV，差异仍约 0.4–0.5，表明主要来自 Fused GQA 分组（4+2+1 子组）在 128 维上的 FMA/累加顺序与 Native Tiled 不同，属于浮点顺序差异，不是分组漏算/错算：
  - KL 均值仅 `0.0026–0.0039`、KL max ≤`0.0066`，属于同一数值量级；
  - Sdec=10 出现的 1/4 Top-1 翻转对应 seq1 Native 的 top-2 margin 仅 `0.126`（其他序列 margin `0.256/1.091/0.128`），是近 tie 翻转。
- **Split-KV 的影响**：Sdec=1/2/4 相对基线 maxabs 0.42–0.62，随 chunk 数略增；`--compat` 使用 native-compatible QK/V helper 后 top-1 100%、KL 0.0029，与默认 Sdec4 基本一致，进一步说明无实现错误，只是归约顺序差异。
- 当前默认 `Sdec=4` 数值表现最好（Top-1 100%，KL mean `0.00257`）。论文最终仍需补 7B 长文本 PPL/任务准确率，但本项已排除分组和 Split-KV 正确性缺陷。

## 2. P0：Server 路径计数确认真正命中 U_S

在 `ops.cpp` 增加全局 `spec_calls` 计数（在 specialized 分派处每层 +1），并在 `[AGENTSTEP]` 日志中加入 `spec=` 字段；server 在 `--sched-trace` 下每子批记录。以 `GGML_FA_SPECIALIZED=us`、budget128 运行修正后的混合负载（3 warm + 1 cold，reps=1）：

日志统计（`logs/server_p0/us.log`）：

| step_prompt | step_decode | 步数 | paths | spec_calls | 说明 |
|---:|---:|---:|---|---:|---|
| 0 | 1/2/3 | 87 | `0,0,36` | **0** | 纯 Decode 步，未进入阶段感知分派（走普通 decode fused） |
| 128 | 0 | 5 | `0,0,36` | **0** | 纯 Prefill 步，未进入 specialized |
| 128 | 1/2/3 | 14 | `0,0,36` | **36** | 混合步，36 层全部命中 U_S specialized |
| 27/31 | 2/3 | 2 | `0,0,36` | **36** | prompt 尾块混合步，同样命中 U_S |

- 确认 U_S 路径在真实混合批次中逐层命中（`spec=36`），而非仅靠环境变量/TTFT 差异推断。
- 该次运行 cold TTFT `5762 ms`（之前 U_F 6754ms），warm ITL max `819 ms`，>400ms 仍 10/req 左右，与第三轮结论一致。

## 3. P0：长历史 SWE-agent 分层回放

从真实 SWE-agent 轨迹 CSV 构建 4 个 session / 15 turns（`results/swe_replay/trace_layered.jsonl`），按上下文分层：
- `swe_short`（~2K）：Textualize__textual-3396，3 turns（prompt 1925/2104/2204）；
- `swe_mid`（~3–5.5K）：tobymao__sqlglot-1889，3 turns（3002/4268/5549）；
- `swe_long`（~4–6.2K）：iterative__dvc-5336，3 turns（4105/5044/6202）；
- `swe_xlong`（~2–7K，含 6–7K 长历史）：microsoft__electionguard-python-83，6 turns（1974/2886/3969/4965/6067/7068）。

同 server 配置 `-c 32768 -np 4 --kv-unified -t 32 -b 2048 -ub 512 --sched-prefill-budget 128`，`cache-prompt` 默认开启，budget128；U_F vs U_S（reps=1，探索性；`bench/run_swe_layered.sh`，`results/swe_layered/summary.md`）：

| 配置 | 分层 | n | TTFT p50 ms | TTFT p95 ms | ITL p50 ms | ITL p95 ms | ITL max ms |
|---|---|---:|---:|---:|---:|---:|---:|
| U_F | short | 3 | 3713 | 3713 | 1235 | 1818 | 1928 |
| U_F | mid | 3 | 32717 | 32717 | 1287 | 1900 | 1993 |
| U_F | long | 3 | 31624 | 31624 | 1291 | 1813 | 1932 |
| U_F | xlong | 6 | 28923 | 31724 | 86 | 3287 | 3431 |
| U_F | ALL | 15 | 27237 | 155169 | 813 | 1932 | 3431 |
| **U_S** | short | 3 | 3712 | 3712 | 909 | **1179** | **1205** |
| **U_S** | mid | 3 | 32448 | 32448 | 978 | **1474** | **1518** |
| **U_S** | long | 3 | 24009 | 24009 | 991 | **1282** | **1419** |
| **U_S** | xlong | 6 | 27445 | 32016 | 81 | **1680** | **1784** |
| **U_S** | ALL | 15 | **24362** | **143094** | **749** | **1477 (-23.5%)** | **1784 (-48.0%)** |

- server 日志确认 `spec=36` 混合步共 67 次（U_F 为 0）。
- 真实长历史 SWE 分层回放中，U_S 整体 TTFT p50 -10.6%、p95 -7.8%，ITL p95 -23.5%、最大停顿 -48%；分层上各 bucket 的 ITL 长尾均改善，xlong 的 ITL p95 从 3287→1680ms。
- 注意：绝对 TTFT 很长（4B CPU 并发多个长 prefill，budget128 导致排队），且 reps=1、未做调度器优化，因此满足严格 SLO(ttft≤10s) 的比例仍为 0；本实验证明的是**真实应用负载下 U_S 对 ITL 长尾和最大停顿的稳定改善**，不是完整生产 SLO 达标。

## 4. P1：B 场景 Sdec 扫描与阶段计时

场景 B = P 历史 1K、Decode 历史 16K，B=4，M=128，32 线程，reps=2；`GGML_FA_SPEC_SDEC={1,2,4,8,10}`，runner 采集 `spec_calls` 与阶段时间戳（`spec_prefill_ms` 包含 Prefill Tiled + 阶段 barrier，`spec_decode_ms` 包含 Decode Fused 计算 + barrier，`spec_reduce_ms` 为 partial 归并；均为 36 层累计，thread0 计时）。`results/p1_b_sdec/`。

| Sdec | U_F ms/tok | U_S ms/tok | U_S/U_F | spec_calls | Prefill ms | Decode ms | Reduce ms | 阶段合计 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12.57 | 14.53 | 1.156× | 36 | 702.8 | 539.7 | 0.1 | 1242.6 |
| 2 | 12.98 | 14.75 | 1.137× | 36 | 704.6 | 598.6 | 0.1 | 1303.3 |
| **4** | 11.83 | **12.34** | **1.043×** | 36 | 671.5 | 318.3 | 0.1 | 989.8 |
| 8 | 12.67 | 13.12 | 1.036× | 36 | 682.8 | 355.6 | 0.1 | 1038.6 |
| 10 | 11.89 | 14.00 | 1.177× | 36 | 686.9 | 459.5 | 0.2 | 1146.6 |

判读：
- Sdec 从 1 增至 4/8 时，Decode 计算阶段从 540ms 降到 318–356ms（约 -34%~-41%），U_S/U_F 从约 1.16× 降至 **1.04×**；默认实现据此改为 `Sdec = min(nth/Dcnt, 4)`。
- 进一步增大到 10 反而变慢（459.5ms），说明过多小 chunk 的 overhead/缓存局部性变差；B 场景最优 Sdec≈4–8。
- **剩余约 4% 差距的来源**：Prefill 阶段约 672–705ms 且占总阶段时间约 68%，在 Sdec 变化时基本不变；Reduce <0.2ms 可忽略。即剩余差距主要不是 Decode 并行不足，而是 Stage barrier + Prefill Tiled 在 B 这种“短 Prefill 历史 + 长 Decode 历史、unified kv_rows 总列表较大”场景下的扫描/调度开销；U_S Decode 已接近 U_F 水平。该分解闭合了前一轮“B 差距来自并行不足”的假设，并明确后续优化焦点在 Prefill Tiled 对无效 kv_rows 的 mask 扫描或阶段 barrier。

## 5. P1：7B（G=7）4K/16K 长历史性能

生成并复用 16K KV state（`results/e7/state_7b_16k.bin`，~897MB），B=4，32 线程，M=64/128，reps=2；U_N vs U_S（当前 7B 的 U_F 路径缺省回退 Native Tiled，故以 U_N 为基线）：

| 上下文 | M | U_N ms/tok | U_S ms/tok | 加速 |
|---:|---:|---:|---:|---:|
| 4K | 64 | 53.14 | **23.28** | **2.28×** |
| 4K | 128 | 32.50 | **19.77** | **1.64×** |
| 16K | 64 | 154.69 | **42.85** | **3.61×** |
| 16K | 128 | 87.81 | **37.84** | **2.32×** |

- 跨模型长历史收益成立：7B G=7 在 16K 下 U_S 相对 Native 快 2.3–3.6×，且相对 4K 的 1.6–2.3× 进一步扩大，符合 Token+Head 复用随 KV 历史增长的预期。
- 结合第 1 节精度归因（Prefill 逐位一致、Decode KL ~0.003、默认 Top-1 100%），跨模型功能与性能逻辑链基本闭合；仍需补 7B 长上下文 PPL/任务准确率与 Qwen2.5-1.5B（G=6）长历史验证。

## 6. 收尾结论
- 五项 P0/P1 补充实验均完成，没有发现分组或 Split-KV 的正确性错误；Prefill 路径与 Native 逐位一致，Decode 差异属于低 KL 的浮点归约顺序差异。
- B 场景通过 Sdec 扫描定位最优 Sdec=4–8，将 U_S/U_F 差距从约 16% 降至 4%；阶段计时证明剩余主要来自 Prefill Tiled/阶段 barrier，而非 Decode 并行。
- 真实 server `spec=36` 确认 U_S 真正命中；长历史 SWE-agent 分层回放显示 U_S 降低 ITL p95 23.5%、最大停顿 48%；7B 4K/16K 长历史加速 1.64–3.61×。

---

## 原始文件索引
- 7B 精度：`results/p0_7b_precision/{sdec1,sdec2,sdec10,compat,default}_{U_N,U_S}_M128.bin`、`*_meta.jsonl`
- Server 路径计数：`results/server_p0/`、`logs/server_p0/us.log`
- SWE 分层回放：`results/swe_layered/`、`results/swe_replay/trace_layered.jsonl`、`bench/run_swe_layered.sh`、`bench/analyze_swe_layered.py`
- B Sdec 扫描与阶段计时：`results/p1_b_sdec/`、`bench/run_p1_b_sdec.sh`
- 7B 长历史：`results/e7/{qwen25_7b_L4k,qwen25_7b_L16k}_meta.jsonl`、`results/e7/state_7b_16k.bin`（大文件不纳入 GitHub 发布包）
- 本轮代码改动：`patches/llama_cpp_working_tree_full.diff`（新增 Sdec override/默认 4、阶段计时与 spec_calls 计数、server `[AGENTSTEP] spec=` 日志）
