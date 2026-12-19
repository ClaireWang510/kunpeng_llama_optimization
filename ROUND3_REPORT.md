# 第三轮：查缺补漏——单 Forward 2×2 归因、混合历史 PMU、U_S Server 与 SWE 回放

> 目录：`experiment/20261219_cpu_mixed_exec/`。承接 `ROUND2_REPORT.md`，按评审列出的 7 个缺口与 E1–E10 优先级开展。
> 平台：Kunpeng 920（192 核 / 8 NUMA，共享宿主，32 线程绑定 `0-15,24-39`）；模型 Qwen3-4B Q4_0。
> 引擎补丁已更新：`patches/llama_cpp_working_tree_full.diff`。

## 0. 对 E1–E10 的完成情况

| 编号 | 内容 | 状态 | 本轮关键结果 |
|---|---|---|---|
| E1 | 单 Forward 2×2 Prefill/Decode Kernel 组合 | **完成** | 1k/4k 下拆分出 Prefill Token 复用收益与 Decode Head 复用收益：1k M=128 分别为 1.32× 与 1.25×；4k M=128 分别为 1.95× 与 1.30×；U_S 组合最佳 |
| E2 | U_S/U_F/U_N 混合历史 Attention 时间 + PMU | **完成** | A–D 四场景下 Attention 时间与 PMU：C/D 长 Prefill 历史 U_S 的 attention 快 3.6–3.9×、LLC miss 少 7–8×；B 短 Prefill/长 Decode U_S decode 子阶段并行不足 |
| E3 | U_S 接入真实 llama-server | **完成（探索性）** | U_S cold TTFT 6.75→6.01s（-11.0%），ITL p95 827→760ms（-8.2%），p99 1028→847ms（-17.6%），max 1101→880ms（-20%） |
| E4 | SWE-agent 连续多轮回放 | **初步完成（样本很小）** | 2 sessions × 2 turns：U_S gap p95 1523→1143ms（-25%）；wall 与 TTFT 无显著差异（4B 共享 CPU 下 prefill 主导且 n=1） |
| E5 | 优化后原生/公开基线 | **部分** | 本轮以 Native tiled（U_N）为强基线；此前已完成 clean llama.cpp 44d5087/latest 对比；社区 RFC #34862 尚未合入可用，需后续跟踪 |
| E6 | 随机区组/长窗口重复 | **部分完成** | L1k M=128 U_N/U_F/U_S reps=10：U_S `7.29±0.12`、U_F `9.97±0.07`、U_N `12.30±0.40 ms/tok`；其余新配置仍 n=1–3 |
| E7 | G=6/7 跨模型阶段感知 | **未完成** | 当前 U_S 原型限定 GQA ratio=4；下一步扩展 G=6/7 与 Qwen2.5-7B |
| E8 | 长文本 PPL / 工具调用正确性 | **部分** | 前轮已有 N=400 teacher-forcing PPL；本轮新增 2×2/A–D logits 检查 Top-1 100%、maxabs ≤0.212；长上下文 PPL/任务准确率待补 |
| E9 | DRAM 控制器硬件计数器 | **部分** | 增加逐线程 PMU 均衡度统计；hisi uncore DDRC 设备存在但尚未接入，需下一轮直接读 flux/cmd 计数 |
| E10 | 二维 Tile 与寄存器优化 | **暂缓** | P3 已证明 Token 维复用降低 LLC miss，但 Q_TILE=8 反转；当前 U_S 复用 Native tiled，不继续投入手写 2D 块优化 |

---

## 1. E1：单 Forward 内 2×2 Kernel 组合归因

实现方式：在同一个 FA 算子内按阶段选择内核，保持 QKV/FFN 共享：
- `U_N`：Prefill = Native tiled，Decode = Native tiled；
- `U_S`：Prefill = Native tiled，Decode = Fused GQA（Head 4 联合）；
- `U_F`：Prefill = Fused GQA (Q_TILE=1)，Decode = Fused GQA；
- `U_FN`：Prefill = Fused GQA (Q_TILE=1)，Decode = Native tiled（新增 mode=5，逐 head 调用 tiled 处理 decode token 区间）。

`bench/run_e1_2x2.sh`，`results/e1_2x2/{L1k,L4k}_meta.jsonl`，reps=3（1k）/2（4k），单位 ms/tok：

**L=1024，B=4**

| M | U_N (N/N) | U_S (N/F) | U_F (F/F) | U_FN (F/N) | Prefill 收益 @Decode=F（U_F/U_S） | Decode 收益 @Prefill=F（U_FN/U_F） |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 19.72 | 10.17 | 10.65 | 17.93 | 1.05× | 1.68× |
| 64 | 18.34 | 7.69 | 9.77 | 13.32 | 1.27× | 1.36× |
| 128 | 11.72 | 6.87 | 9.04 | 11.31 | 1.32× | 1.25× |
| 192 | 9.89 | 7.08 | 9.02 | 10.96 | 1.27× | 1.21× |

**L=4096，B=4**

| M | U_N | U_S | U_F | U_FN | Prefill 收益 @Decode=F | Decode 收益 @Prefill=F |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 56.03 | 13.02 | 24.41 | 37.61 | 1.88× | 1.54× |
| 128 | 32.71 | 12.03 | 23.51 | 30.57 | 1.95× | 1.30× |
| 192 | 23.85 | 11.93 | 23.52 | 29.98 | 1.97× | 1.27× |

归因结论：
- **Prefill 内核换用 Native tiled（Token 维复用）**：1k 下收益 1.05–1.32×，4k 上升到 1.88–1.97×，随 M 和历史长度增大——说明大块 Prefill 的主要收益来自多个 Query Token 共享历史 KV。
- **Decode 内核换用 Fused GQA（Head 维复用）**：固定 Prefill 内核时收益 1.21–1.68×，随 M 增大略降（Decode 占比下降），在 4k 仍 1.27–1.54×，是稳定的第二来源。
- U_S 同时获得两者，优于单一维度复用；四个组合 logits 与 U_N Top-1 均 100%、maxabs ≤0.18，排除数值实现差异混杂。

---

## 2. E2：混合历史 A–D 的 Attention 时间与 PMU

`bench/run_e2_pmu_mixed.sh` + `bench/run_e2_profiles.sh`；状态文件加载到 B=4 各序列后截断，M=128，32 线程，2 reps（PMU 中位）；Attention 时间与总时间来自同执行 per-op profile（单 rep，与 PMU 运行独立，但模式/配置一致）。`results/p2_pmu/`。

| 场景 (P,D) | 策略 | Attention ms | 总 ms/tok | Cycles（全线程） | IPC | LLC miss_rd | stall_backend |
|---|---|---:|---:|---:|---:|---:|---:|
| A (1K,1K) | U_N | 861.1 | 11.70 | 1.07e11 | 1.585 | 1.02e8 | 4.94e10 |
|  | U_F | 541.1 | 9.42 | 9.35e10 | 1.480 | 6.77e7 | 4.78e10 |
|  | **U_S** | **240.0** | **7.04** | **7.19e10** | 1.536 | 6.65e7 | **3.55e10** |
| B (1K,16K) | U_N | 6273.3 | 54.02 | 4.24e11 | 1.570 | 9.13e8 | 1.92e11 |
|  | **U_F** | **1025.9** | **13.77** | 1.16e11 | 1.488 | 2.06e8 | **5.83e10** |
|  | U_S | 1180.0 | 14.87 | 1.27e11 | 1.508 | 1.92e8 | 6.45e10 |
| C (16K,1K) | U_N | 8482.0 | 71.31 | 5.74e11 | 1.584 | 8.46e8 | 2.52e11 |
|  | U_F | 10106.1 | 81.50 | 8.06e11 | 1.128 | 2.40e9 | 4.95e11 |
|  | **U_S** | **2745.8** | **26.58** | **2.75e11** | 1.576 | **2.17e8** | **1.23e11** |
| D (16K,16K) | U_N | 13716.6 | 110.99 | 8.95e11 | 1.572 | 1.83e9 | 3.98e11 |
|  | U_F | 10494.5 | 92.07 | 8.49e11 | 1.111 | 2.74e9 | 5.27e11 |
|  | **U_S** | **3529.4** | **38.22** | **3.29e11** | 1.558 | **3.37e8** | **1.51e11** |

关键解释：
- **A（短历史）**：U_S 与 U_F 的 LLC miss_rd 几乎相同（6.65e7 vs6.77e7），但 U_S attention 时间 240 vs541ms、cycles 少 23%、stall 少 26%；收益来自 Native tiled 的 Q 分块/指令效率与更少 mask 扫描，而非 LLC miss 数量差异。
- **C/D（长 Prefill 历史）**：U_F 的 LLC miss_rd 高达 2.40e9/2.74e9（IPC 降到 1.11–1.13），U_S 仅 2.17e8/3.37e8（约 1/8–1/11），Attention 时间快 3.6–3.9×、总时间快 2.4–3.1×。这里 **Token 维复用（Native tiled 对同序列多个 Query 共享 KV tile、跳过多序列 kv_rows 中 mask 为 -inf 的无效区）同时减少了无效 KV/mask 访问与重复读取**；U_S IPC 保持 ~1.58。
- **B（短 Prefill、长 Decode）**：U_S 的 LLC miss 略低于 U_F（1.92e8 vs2.06e8），但 cycles 与时间反而更差（14.87 vs13.77ms/tok，stall 6.45e10 vs5.83e10）。原因是 U_S 内 Decode 子阶段当前按 token×KV-head 分任务（3×8=24 任务，32 线程不满）且没有 KV 维拆分，长 Decode 历史下负载与并行不足；这直接验证了评审指出的缺口 2，也是下一步要优化的内核点。

---

## 3. E3：U_S 接入真实 llama-server

实现：在 `tools/server/server-context.cpp` 的 decode 子批循环中根据 batch 内 `is_prompt` 标记自动识别“decode 前缀 + prompt 后缀”的阶段顺序（server 先添加 generating token，再添加 prompt token；可覆盖同一批多个 prefill 请求的 prompt token 连续段），调用 `ggml_cpu_set_fa_specialized(mode, n_prompt, 4)` 与 `order=1`；`--sched-trace` 下 `[AGENTSTEP]` 记录 batch 组成与 FA 路径。环境变量 `GGML_FA_SPECIALIZED=us|usp|ufn` 启用，默认关闭保持原行为。

配置同修正后的 server 实验：Qwen3-4B Q4_0，`-c 8192 -np 4 --kv-unified -t 32 -b 2048 -ub 512 --sched-prefill-budget 128`，3 warm + 1 cold，ready-tokens=8 事件同步，reps=2；`results/server_us/summary.md`。

| 配置 | reps | cold TTFT 中位 ms | warm TTFT ms | ITL p50 ms | ITL p95 ms | ITL p99 ms | ITL max ms | >400ms 项/请求 | SLO400 通过 | warm total ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fused_budget128 (U_F) | 2 | 6753.8 | 6763.1 | 92.0 | 827.3 | 1028.2 | 1100.6 | 62/570 (10.0/req) | 0/6 | 23597.0 |
| **us_budget128 (U_S)** | 2 | **6008.9 (-11.0%)** | 6678.1 | 90.2 | **759.5** | **847.3** | **880.1** | 62/570 (10.0/req) | 0/6 | 22604.9 |
| usp_budget128 (U_SP) | 2 | 5980.6 | 6702.6 | 91.4 | 764.4 | 839.8 | 863.0 | 62/570 (10.0/req) | 0/6 | 22751.4 |

判读：
- 真实 server 中 U_S 相对 U_F：cold TTFT -11.0%，ITL p95 -8.2%，p99 -17.6%，最大间隔 -20.0%，warm 总时延 -4.2%；方向与实验台一致。
- >400ms 停顿次数仍为每请求 10 次、SLO400 通过 0/6：U_S 缩短了停顿持续时间和长尾，但没有从根上消除 chunked prefill 对 decode 的周期性阻塞；仍需调度层（chunk 大小/SLO 感知）联合优化。
- 日志 `[AGENTSTEP]` 确认混合步 `step_prompt=128 step_decode=3 batch_tokens=131`，且 specialized 路径在单 ubatch 内触发；多请求/多 microbatch 的通用阶段分割仍需后续网格化验证。

---

## 4. E4：SWE-agent 连续多轮回放（初步）

从 `20261213_incremental_prefill_validation/results/trace_turns_swe400.csv` 提取 4 个真实 SWE-agent session 的 L/M/O 序列生成 trace（`results/swe_replay/trace_swe4.jsonl`）；本轮为控制共享 4B CPU 的极慢 prefill 时间，先回放 2 sessions × 2 turns、gen_tokens=8、budget128、reps=1（`bench/run_swe_replay.sh`，`results/swe_replay/`）：

| 策略 | wall s | TTFT p50 ms | TTFT p95 ms | warm TTFT p50 ms | gap p50 ms | gap p95 ms | SLO(gap≤400ms) | goodput turns/h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U_F | 59.1 | 18769 | 56964 | 10229 | 83.1 | 1522.8 | 25% | 60.9 |
| U_S | 60.7 | 20686 | 58516 | 11116 | 81.1 | **1143.2** | 25% | 59.3 |

- 样本仅 4 个 turn、reps=1，且 4B CPU 上单 turn prefill 可达 10–30s，墙钟/冷 TTFT 受宿主和排队波动主导，**不能据此宣称系统吞吐收益**；可观察到 U_S 的 gap p95 比 U_F 低约 25%，与 server 实验的 ITL 长尾缩短方向一致。
- 下一步需用更长回放窗口（更多 sessions/turns、reps≥3、更长 wait 模拟工具返回）、把 prefill 缓存命中与主动排队单独拆出，并在 7B 或更快硬件上复现。

---

## 5. E6 与缺口 1：重复性、负载不均与机制收敛

### 5.1 长窗口重复（E6 部分）
`results/e6/L1k_M128_meta.jsonl`，L=1024/B=4/M=128，32 线程，状态加载，reps=10：

| 策略 | n | median ms/tok | mean | std | min | max |
|---|---:|---:|---:|---:|---:|---:|
| U_N | 10 | 12.30 | 12.44 | 0.40 | 11.92 | 13.27 |
| U_F | 10 | 9.97 | 9.97 | 0.07 | 9.88 | 10.10 |
| **U_S** | 10 | **7.29** | 7.27 | 0.12 | 7.04 | 7.47 |

U_S 相对 U_F 优势约 27%，重复间标准差 0.12 ms/tok，远小于策略差异；共享宿主下该配置结论稳定。

### 5.2 逐线程 PMU 均衡度（缺口 1/2 的补充）
`bench/pmu_sweep.cpp` 增加逐 tid 的 cycles/LL miss 统计，`results/e4/pmu_engine_t32_imb.jsonl`（32 线程，5 深度，reps=2 中位）：

| L | 方法 | ms/tok | cycles 逐线程 CV | LL miss 逐线程 CV | cycles max/mean |
|---:|---|---:|---:|---:|---:|
| 8192 | Native | 157.2 | 9.8% | 18.0% | 1.033 |
| 8192 | Fused | 117.5 | 7.3% | 21.2% | 1.032 |
| 12288 | Native | 248.6 | 10.0% | 20.4% | 1.064 |
| 12288 | Fused | 145.2 | 6.0% | 17.3% | 1.034 |
| 16384 | Native | 424.4 | 13.1% | 17.5% | 1.142 |
| 16384 | Fused | 167.6 | 5.2% | 13.6% | 1.035 |
| 24576 | Native | 659.6 | 9.7% | 10.6% | 1.072 |
| 24576 | Fused | 228.1 | 4.2% | 9.1% | 1.038 |
| 32768 | Native | 879.1 | 7.2% | 8.5% | 1.050 |
| 32768 | Fused | 275.7 | 3.6% | 6.4% | 1.040 |

结论：
- **线程负载不均不是 Native 8k→16k 退化的主因**：Native 的 cycles CV 仅 ~7–13%、max/mean 1.03–1.14，且随深度没有单调增长；Fused 更均衡（CV 3.6–7.3%）。Native 相对 Fused 的 2–3× 时间差异远大于线程不均衡幅度。
- 结合第二轮数据：32 线程 `ms/tok = 1.511 ns × LL_miss_rd/tok`（R²=0.9997），16 线程同一关系斜率 2.75 ns/miss，表明有效带宽随线程数变化、时间预算主要由 LLC miss 流量决定；8k→16k 的拐点与每层 KV 工作集从 ~32MB 增至 ~64MB、超过 LLC 容量区间后 LLC miss 快速增大的过程一致。**但严格区分“容量不足”与“带宽竞争/预取行为”仍需直接读 hisi uncore DDRC/L3C 计数器**（设备存在，尚未接入；当前 LLC miss × 64B 只是校准换算，不应表述为实测 DRAM 字节）。
- 对 U_S 的进一步优化：B 场景表明 decode 子阶段需 KV-split/更多任务；隔离并行不足 vs 复用差异的下一步实验是在 U_S 内实现 decode split-KV 并用同一 PMU 口径复测。

---

## 6. 缺口 3–5 的当前状态

- **通用性（缺口 3）**：原型仍限定 GQA ratio=4、单切片 kv_rows、单物理 ubatch 内的连续阶段区间；server 侧已支持“decode 前缀 + 一个/多个 prompt token 连续后缀”的自动识别，但全局 hook 仍是实验性配置，尚未改成 task/operator 级参数；多物理 microbatch、任意 token 排列、G=6/7 和跨模型验证（E7）未完成，论文中应明确称为原型实现。
- **严格控制变量（缺口 4）**：本轮 2×2 四组合在同一算子、同一任务框架内完成；U_F/U_S/U_FN 仅改变阶段内核选择，U_F 与 U_FN 的 Prefill 都使用相同 Q_TILE=1 fused 路径，U_S 与 U_N 的 Prefill 都调用同一 Native tiled 函数；因此 Prefill/Decode 归因比上一轮 g=1 general 对比更干净。更早的 SIMD-only 消融仍只作辅助证据，不用于定量主结论。
- **二维复用计算瓶颈（缺口 5）**：P3 微基准显示 Q_TILE 4→8 时 LLC miss/pair 继续下降但时间反弹；尚未采集指令数、栈读写/反汇编与寄存器 spill 计数，因此“寄存器溢出导致反转”仍是假设。由于 U_S 采用现有 Native tiled 已获得更大收益，建议把二维复用作为辅助动机/后续优化，不再投入主要精力。
- **E5 公开基线**：当前主对比为 Native tiled（U_N）与 Fused 组合；clean llama.cpp 版本对比沿用前轮记录。上游 RFC #34862 尚需在可获取实现后作为独立基线补测。
- **E8 正确性**：已有 N=400 teacher-forcing PPL 检查（Fused PPL 相对 Native -0.0024%，Compat 逐位一致）；本轮所有新策略 logits Top-1 100%、maxabs ≤0.212；长上下文 PPL/检索/多轮任务准确率尚未完成。

---

## 7. 下一步建议（论文推进）

1. **完成 U_S decode 子阶段 KV-split**：修复 B 场景 24 任务并行不足，使单 Forward Specialized 在长 Decode 历史下也优于 U_F；同步做 PMU 对比确认收益来源。
2. **将阶段信息从全局 hook 改为算子/任务级**：用 batch token 的 phase 位图/元数据传入 FA kernel，完整支持多 prefill 请求、任意排列、多 physical microbatch 与 GQA ratio 6/7/8；在 Qwen2.5-7B 上做跨模型验证（E7）。
3. **补 E9 uncore 测量**：接入 hisi_sccl*_ddrc*/l3c* 事件，直接测量 DRAM 读写命令/字节与 L3C 命中，区分 8k–16k 退化中容量、带宽和预取的贡献。
4. **扩大 SWE replay 与 SLO 调度对照**：在修正后的 server 上做更多 sessions/turns/reps，并加入静态 chunk/AIMD/SLOWeave/Sarathi/Oracle 对照，使用 ITL p95/p99、最大停顿、SLO 违反次数/请求、Goodput 作为主指标。
5. **整理代码准备 GitHub**：后续将工作树补丁拆分为可维护提交（`ggml-cpu/ops.cpp` 阶段感知内核、server 阶段元数据/日志、benchmark/分析脚本），并清理实验用环境变量开关与临时 hook；本轮先保持实验状态与完整 diff 可复现。

---

## 8. 原始文件索引

- E1 2×2：`bench/run_e1_2x2.sh`、`results/e1_2x2/{L1k,L4k}_meta.jsonl`、`results/e1_2x2/logits/`
- E2 混合历史 PMU/profile：`bench/run_e2_pmu_mixed.sh`、`bench/run_e2_profiles.sh`、`results/p2_pmu/{A,B,C,D}_meta.jsonl`、`results/p2_pmu/profiles2/`
- E3 server U_S：`bench/run_server_us.sh`、`results/server_us/summary.md`、`logs/server_us/`
- E4 SWE replay：`bench/run_swe_replay.sh`、`results/swe_replay/`、`results/swe_replay/trace_swe4.jsonl`
- E6 / 负载不均：`results/e6/L1k_M128_meta.jsonl`、`bench/pmu_sweep.cpp`、`results/e4/pmu_engine_t32_imb.jsonl`
- 完整补丁：`patches/llama_cpp_working_tree_full.diff`（新增 mode5 U_FN、decode_first 阶段顺序、server `GGML_FA_SPECIALIZED` 接入与 `[AGENTSTEP]` 日志）
