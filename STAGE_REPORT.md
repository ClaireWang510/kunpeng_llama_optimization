# 阶段性研究报告：面向混合 Prefill/Decode 的 CPU Attention 数据复用与阶段感知执行

> 标题（工作）：*Understanding Data Reuse and Phase-Aware Attention Execution for Mixed Prefill-Decoding on CPUs*
> 平台：Kunpeng 920（192 核 / 8 NUMA，每节点 24 核；共享宿主）
> 模型：Qwen3-4B Q4_0（主模型），Qwen2.5-7B Q4_K_M（GQA ratio=7 初步验证）
> 引擎：llama.cpp `44d5087` + 本工作补丁
> 报告整理日期：2026-12-19

---

## 1. 研究背景与问题

在 Agent 与工具调用类推理服务中，同一时刻往往同时存在：

- 长历史上下文的 Decode 请求（单序列 1 个新 Query Token）；
- 到达的 Prefill / 工具返回增量请求（同一序列多个 Query Token）。

Prefill 与 Decode 在 Query Token 数、KV 共享方式和缓存工作集上显著不同：
- Decode 最适合利用 **Head 维度复用**：同一 GQA Group 的多个 Query Head 共享一次 K/V 读取；
- Prefill 更适合利用 **Token 维度复用**：同一序列多个 Query Token 共享历史 KV Tile；
- 统一 Attention 执行方式无法同时最优化两种复用，且长上下文下 CPU 缓存/内存带宽成为瓶颈。

本工作围绕三个研究问题展开：
- **RQ1**：CPU Attention 的最优计算方式由什么决定（Query 数、历史 KV 长度、GQA ratio、线程数、物理 Microbatch）？
- **RQ2**：能否在一次 Forward 内同时利用 Head 维与 Token 维复用（阶段感知 Attention）？
- **RQ3**：底层复用效率如何影响真实服务 TTFT / ITL / SLO？

---

## 2. 核心实现

补丁位于 `patches/llama_cpp_working_tree_full.diff`（相对 llama.cpp `44d5087`）。

### 2.1 CPU Flash-Attention 内核扩展（`ggml/src/ggml-cpu/ops.cpp`）
1. **GQA Fused Decode 路径**（原有+扩展）：
   - Fused GQA：同一 KV Head 下最多 4 个 Query Head 一次读取 K/V、联合 QK/V 计算；
   - 支持 unified `kv_rows`、多序列/多 stream、非连续混合长度、逐 token mask；
   - 支持 GQA ratio 1–8（按 4/2/1 子组拆分），扩展到 Qwen2.5-7B（G=7）。
2. **移除人为 16-token 快路径边界**：
   - 原实现 `neq1 <= 16` 导致混合批总 token >16 全部回退 dense/tiled；
   - 现统一命中 GQA fused / specialized 路径；保留 `GGML_FA_MULTI_MAX_N=16` 仅用于同二进制复现旧边界对照。
3. **单 Forward 阶段感知 Attention（U_S / U_SP / U_FN / U_SQ）**：
   - 在同一 FA 算子内按 token 阶段选择内核，QKV Projection、FFN、输出投影仍共享一次 Forward；
   - `U_S`：Prefill Token 调用 Native Tiled（Token 维复用），Decode Token 调用 Fused GQA（Head 维复用，含 KV-split）；
   - `U_SP`：同上但不插入阶段间 barrier，由同一线程池自然调度；
   - `U_FN`：Fused Prefill + Native Tiled Decode（用于 2×2 归因）；
   - `U_SQ`/`U_SPQ`：实验性 2D Head×Query Tile Fused Prefill 块。
   - 支持 server batch 的“decode 前缀 + prompt 后缀”阶段顺序识别（`ggml_cpu_set_fa_specialized_order`）。
4. **Decode 子阶段 KV-split**：
   - `Sdec = clamp(nth / Dcnt, 1, 16)`，使用 `params->wdata` partial 缓冲 + online softmax 归并，解决当前阶段 decode 任务数不足问题；实验表明 B 场景剩余 12% 差距来自 barrier/reduce/mask 扫描等而非单纯任务数（见第 5 节负结果）。
5. **轻量 per-op profiling 与 FA 路径计数**：`GGML_OP_PROFILE=1` 输出 attention/FFN 等分类耗时与 FA 路径计数，支持多序列与 mixed batch。

### 2.2 Server 侧支持（`tools/server/server-context.cpp` 等）
- 现有调度/预算/追踪补丁：`--sched-policy`、`--sched-prefill-budget`、动态 AIMD 预算、`--sched-trace`、每请求 JSONL 追踪；
- 本轮新增 `[AGENTSTEP]` 每步日志：prompt/decode token 数、batch 大小、ubatch 配置、FA 路径计数；
- 通过 `GGML_FA_SPECIALIZED=us|usp|ufn` 在真实 llama-server 启用单 Forward 阶段感知内核；
- 修正 server 压测客户端：每个 warm 请求流式收到 8 个 Decode Token 后通过 `asyncio.Event` 同步再发送 cold 请求，并记录完整 ITL 分布与 SLO 统计。

---

## 3. 主要实验结果

### 3.1 16-token 悬崖确认是人为实现阈值（E2a）
同一二进制 `GGML_FA_MULTI_MAX_N=16`（旧边界）vs 无限制：

| B=4 M | 总 N | 旧边界 Fused ms/tok | 无限制 Fused ms/tok | 旧边界 paths |
|---:|---:|---:|---:|---|
| 13 | 16 | 11.91 | 正常命中 | [0,0,36] |
| 14 | 17 | 20.39 | 11.55 | [0,0,0]（回退） |
| 32 | 35 | 18.64 | 10.32 | [0,0,0] |
| 128 | 131 | — | 8.99（Native 11.80） | [0,0,36] |

移除阈值后 B4/B8、混合长短上下文、16 线程均无悬崖；但大 M Prefill 下 Native Tiled 反超（见 3.4）。

### 3.2 Single-Forward 2×2 内核归因（E1）
1k/4k，B=4，同一 FA 算子内仅改变 Prefill/Decode 内核组合：

| 配置 | U_N (N/N) | U_S (N/F) | U_F (F/F) | U_FN (F/N) | Prefill 内核收益 @F-D | Decode 内核收益 @F-P |
|---|---:|---:|---:|---:|---:|---:|
| 1k M=32 | 19.72 | 10.17 | 10.65 | 17.93 | 1.05× | 1.68× |
| 1k M=64 | 18.34 | 7.69 | 9.77 | 13.32 | 1.27× | 1.36× |
| 1k M=128 | 11.72 | 6.87 | 9.04 | 11.31 | 1.32× | 1.25× |
| 1k M=192 | 9.89 | 7.08 | 9.02 | 10.96 | 1.27× | 1.21× |
| 4k M=64 | 56.03 | 13.02 | 24.41 | 37.61 | 1.88× | 1.54× |
| 4k M=128 | 32.71 | 12.03 | 23.51 | 30.57 | 1.95× | 1.30× |
| 4k M=192 | 23.85 | 11.93 | 23.52 | 29.98 | 1.97× | 1.27× |

- Prefill 换用 Native Tiled 的 Token 维复用收益随历史长度增大到约 2×；
- Decode 换用 Fused GQA 的 Head 维复用收益 1.2–1.7×；
- U_S 同时获得两者，且所有组合 logits Top-1 一致。

### 3.3 阶段感知执行性能（U_S vs U_F / S_S）
- 1k、M=32–384：U_S/U_SP 比 U_F 快 **7%–28%**，几乎全配置最优；
- 4k、M=32–192：U_S 比 U_F 快 **17%–41%**；
- 等长历史矩阵中固定 U_S/U_SP 与逐配置 Oracle 的累计耗时差 **仅 0.08%–0.90%**（旧 E1 简单阈值规则也已接近 Oracle，说明复杂动态预测器暂不必要；但见 3.5 历史长度影响）；
- 真实 server（budget128，修正同步）U_S vs U_F：
  - cold TTFT `6754→6009 ms`（-11.0%）；
  - ITL p95 `827→760 ms`（-8.2%），p99 `1028→847 ms`（-17.6%），最大间隔 `1101→880 ms`（-20%）；
  - >400ms 停顿仍约 10 次/请求，SLO400 0/6：内核优化未根除 chunked prefill 对 decode 的周期性阻塞。

### 3.4 长上下文退化与数据复用机制（E4/E2b）
**纯 Decode、真实引擎全线程 PMU（32 线程）**：

| L | 方法 | ms/tok | LL_miss_rd/tok | IPC | stall_backend/cycles |
|---:|---|---:|---:|---:|---:|
| 8192 | Native | 156.1 | 102.2M | 1.107 | 65.4% |
| 16384 | Native | 383.8 | 246.0M | 0.649 | 78.5% |
| 32768 | Native | 789.7 | 519.3M | 0.487 | 82.9% |
| 8192 | Fused | 108.2 | 66.7M | 1.396 | 59.3% |
| 16384 | Fused | 158.5 | 99.9M | 1.239 | 62.6% |
| 32768 | Fused | 256.7 | 167.9M | 1.080 | 66.3% |

- 32 线程：Native `ms/tok = 1.511 ns × LL_miss_rd/tok + 6.54`，**R²=0.9997**；Fused `1.529 ns × LL_miss_rd/tok + 1.67`，**R²=0.9971**；16 线程斜率 `2.40–2.75 ns/miss`。两种内核/两种线程数满足同一线性关系，说明时间主要受 LLC miss 流量控制；32k Fused/Native 流量比 `0.323` 与时间比 `0.325` 一致。
- 逐线程 cycles CV：Native 7–13%，Fused 4–7%，max/mean ≤1.14；线程不均不是 2–3× 退化的主因。
- 机制边界：`LL_miss_rd` 经前轮校准 ~64B/miss 换算只是流量估计；hisi uncore DDRC/L3C 尚未直接接入，严格区分容量不足/带宽竞争/预取行为仍需 E9。

**混合历史 A–D（M=128）Attention 时间 + PMU**：

| 场景 (P,D) | Attention ms U_N / U_F / U_S | LLC miss U_F→U_S | 结论 |
|---|---|---:|---|
| A (1K,1K) | 861 / 541 / **240** | 6.77e7→6.65e7 | 主要收益来自 Native Tiled 分块/指令效率 |
| B (1K,16K) | 6273 / **1026** / 1180 | 2.06e8→1.92e8 | U_S decode 子阶段仍有额外开销 |
| C (16K,1K) | 8482 / 10106 / **2746** | 2.40e9→2.17e8 | Token 维复用使 miss 少 ~11×，Attention 快 3.7× |
| D (16K,16K) | 13717 / 10495 / **3529** | 2.74e9→3.37e8 | miss 少 ~8×，Attention 快 3.0× |

- 相同 M 下 U_S/U_F 比值从 B 的 1.16× 到 C 的 0.29×——最优执行依赖阶段历史 KV 长度，而非仅 M。

### 3.5 Microbatch、2D 复用与稳健性
- **Microbatch**：`ub=2048` 单 microbatch 下 Native/Fused 交叉点约 M≈256–384（M1024 为 8.02/10.10）；`ub=512` 下 M512/1024 发生 2/3 个 ubatch，paths 36→72→108，Native 优势放大到 6.99/10.22；`ub=128` 在 M128 paths=72 时 Native 已反超（8.63/9.73）。调度 batch 与物理 microbatch 必须分开报告。
- **P3 二维 Tile 微基准**（L=16k,Q=128）：G4/Q1→G4/Q4 时 LLC miss/pair `8.09→1.68`，时间 `165.3→152.8ms`；Q8 时 miss/pair 到 `1.00` 但时间反转到 `179.3ms`，表明存在寄存器/计算资源权衡（未直接测栈溢出/指令计数）。
- **长窗口重复**：L1k/M128 reps=10：`U_S 7.29±0.12`、`U_F 9.97±0.07`、`U_N 12.30±0.40 ms/tok`。
- **精度**：422 组 E2 logits 保存点 Top-1 100%、maxabs ≤0.252、meanabs ~0.02–0.03、KL mean ~2.5–9.2e-4；Qwen3-4B teacher-forcing N=400 PPL Native 18.423635 vs Fused 18.423193（-0.0024%），Top-1 98.75%，Compat 逐位一致；4k 保存点出现个别近 tie Top-1 翻转（75%，maxabs ≤0.32）。
- **跨模型 E7**：Qwen2.5-7B（G=7，28 层）L=512 M64/128：U_S 16.35/15.04 vs U_N 19.32/16.53（1.18×/1.10×），28 层全部命中；但 4 个保存点 Top-1 3/4、maxabs 0.566，精度与长上下文待补。
- **SWE-agent 回放（初步）**：2 sessions × 2 turns、reps=1 下 U_S gap p95 `1523→1143ms`（-25%），wall/TTFT 受 4B 慢 Prefill 与小样本主导，不足以宣称系统吞吐收益。

---

## 4. 阶段性贡献

1. **机制层面**：用同执行全线程 PMU 建立了 LLC miss→时间近线性模型，证明长上下文 CPU Decode 的 GQA 复用收益基本定量等价于 LLC miss 流量减少，并给出 Native 8k–16k 拐点的缓存容量/带宽饱和解释（uncore 直接流量仍待补）。
2. **内核层面**：实现单 Forward 阶段感知 Attention，在同一算子内让 Prefill 使用 Token 维 Tiled 复用、Decode 使用 Head 维 Fused GQA 复用，共享 QKV/FFN；2×2 消融严格分离了两类复用收益（1.9× 与 1.2–1.5×）。
3. **系统层面**：真实 llama-server 修正压测后显示 U_S 降低 cold TTFT 11%、ITL p99 17.6%、最大停顿 20%；同时量化了“kernel 加速 ≠ SLO 达标”的剩余调度问题。
4. **通用性初步**：支持 GQA ratio 1–8、decode-first/prompt-suffix server 顺序、unified `kv_rows` 与多序列混合长度；Qwen2.5-7B G=7 初步验证。

---

## 5. 局限性、负结果与未闭合问题

1. **B 场景（短 Prefill 历史 + 长 Decode 历史）U_S 仍慢于 U_F 约 12%**：即使 Decode 子阶段 24→240 任务 KV-split，仍未消除；需按 prefill tiled / decode fused / barrier / reduce 分段计时定位。
2. **机制直接证据**：`LL_miss_rd` 换算不是实测 DRAM 字节；需接入 hisi uncore DDRC/L3C 计数器区分容量不足、带宽竞争与预取。
3. **通用性**：阶段信息仍依赖进程全局实验 hook；当前单 Forward 模式主要覆盖单 physical microbatch、GQA ratio≤8；多 Prefill 请求、任意 token 排列、多 microbatch 与 G=6 长上下文尚未完整验证。
4. **公开强基线**：llama.cpp RFC #34862（Split-KV 多序列/量化 KV/GQA 联合计算）尚无可用实现对照；目前主要基线为 Native Tiled、Fused 及 clean llama.cpp。
5. **服务级统计**：server 每配置仅 reps=2/1；SWE 回放仅 2 sessions×2 turns×1 rep；SLO400 通过率仍为 0/6，需要多档 SLO 与 Static/AIMD/SLOWeave/Sarathi/Oracle 调度对照。
6. **精度**：单个 maxabs 可达 1.1（N=400 teacher forcing），7B 出现 1/4 近 tie 翻转；需补长上下文 PPL、检索与多轮任务级准确率。
7. **动态策略**：等长历史下固定 U_S/Simple Rule 已接近 Oracle（<1%），暂不需要复杂预测器；但 A–D 表明历史长度会改变最优策略，需检验简单“M + P/D 历史”规则是否足够。

---

## 6. 研究决策结论

| 判据 | 结果 | 决策 |
|---|---|---|
| 移除 16 限制后统一 Fused 始终最快 | 否；大 M Native Tiled 反超；U_S 单 Forward 几乎全面最优 | 研究阶段感知 Attention Kernel |
| 不同策略稳定交叉 | 是；A–D 同 M 下策略随历史长度大幅变化 | 保留 KV 工作集感知执行方向 |
| 等长历史需复杂动态选择 | 否；固定 U_S 与 Oracle 差 <1% | 暂不设计复杂预测器 |
| Head/Query Tile 稳定资源权衡 | 是；Q4 降 miss，Q8 时间反转 | 作为辅助机制；U_S 复用 Native Tiled 已获更大收益 |
| Kernel 提速明显但 SLO Goodput 改善有限 | 是；TTFT/ITL 长尾改善但 SLO400 0/6 | 转向执行与 Prefill 调度联合优化 |
| 当前方法跨模型/长历史普遍成立 | 仅 4B 多场景 + 7B 短上下文初步 | 论文需补 G=6/7 长上下文、uncore 与真实 trace 统计 |

---

## 7. 后续工作

1. 分段 profile 定位 B 场景 U_S 的 12% 额外开销，优化 barrier/reduce 或 mask 扫描；
2. 将阶段信息改为算子/任务级参数，支持多 Prefill 请求、任意排列、多物理 microbatch；
3. 接入 hisi uncore DDRC/L3C，补充 G=6/7 长上下文与跨模型验证；
4. 在修正后的 server 上做多档 SLO 与 SLOWeave/Sarathi/AIMD/Oracle 调度对照（ITL p95/p99、最大停顿、SLO 违反次数/请求、Goodput）；
5. 补长文本 PPL、检索和多轮工具调用正确性；
6. 跟踪上游 llama.cpp RFC #34862 作为强基线。

---

## 8. 复现与文件索引

- 完整补丁：`patches/llama_cpp_working_tree_full.diff`（按模块拆分：`0001_cpu_fa_kernels_and_profiling.patch`、`0002_server_scheduler_and_phase_trace.patch`）
- 各轮报告：`REPORT.md`、`ROUND2_REPORT.md`、`ROUND3_REPORT.md`、`ROUND4_REPORT.md`
- 实验代码：`bench/`（`mixed_sweep.cpp`、`exec_strategy_runner.cpp`、`pmu_sweep.cpp`、`reuse_tile_microbench.cpp`、`server_mixed_bench.py`、分析脚本与运行脚本）
- 结果摘要与原始元数据：`results/`（完整二进制 logits 与大日志保留在实验目录，不纳入轻量发布包）
- 实验目录：`/data/home/2601213448/experiment/20261219_cpu_mixed_exec/`

---

## 9. 收尾补充实验（P0/P1，详见 `ROUND5_REPORT.md`）

### 9.1 7B（G=7）数值精度归因
Qwen2.5-7B Q4_K_M，L=512，B=4，M=128，比较 U_N 与 U_S 保存 logits：
- **Prefill（seq0）在 Sdec=1/2/4/10 与 compat 下 maxabs 均为 0.000**，Prefill Native Tiled 路径逐位一致。
- 差异仅出现在 Decode token（seq1–3）：Sdec=1（无 Split-KV）仍有 maxabs ~0.4–0.5、KL mean 0.0031；默认 Sdec=4 时 **Top-1 100%**、maxabs 0.519、meanabs 0.058、KL mean 0.00257；Sdec=10 出现 1/4 近 tie Top-1 翻转（该序列 Native top-2 margin 仅 0.126），KL mean 0.0031；compat 模式 Top-1 100%、KL 0.0029。
- 结论：分组（4+2+1）与 Split-KV 无实现正确性问题；差异为 Fused GQA 与 Tiled 的浮点累加顺序不同，KL 很小，但论文仍需 7B 长文本 PPL/任务正确性验证。

### 9.2 Server 路径计数确认 U_S 真正命中
新增 `spec_calls` 计数并写入 `[AGENTSTEP] spec=`。真实混合负载日志（`logs/server_p0/us.log`）：
- 纯 Decode 步（step_prompt=0, step_decode=1/2/3）：`paths=0,0,36 spec=0`；
- 纯 Prefill 步（step_prompt=128, step_decode=0）：`paths=0,0,36 spec=0`；
- 混合步（step_prompt=128/27/31, step_decode=1/2/3）：**`paths=0,0,36 spec=36`**（36 层全部进入 U_S）。
cold TTFT `5762 ms`，确认 U_S 真实命中且有效。

### 9.3 长历史 SWE-agent 分层回放（U_F vs U_S）
4 sessions / 15 turns，覆盖 short/mid/long/xlong（prompt 最高 7068），budget128，reps=1：
- 整体：TTFT p50 `27237→24362 ms`（-10.6%），TTFT p95 `155169→143094 ms`（-7.8%），ITL p95 `1932→1477 ms`（-23.5%），最大间隔 `3431→1784 ms`（-48.0%）；
- 分层：short ITL p95 `1818→1179 ms`，mid `1900→1474 ms`，long `1813→1282 ms`，xlong `3287→1680 ms`；
- server 日志确认 U_S 混合步 `spec=36` 共 67 次；严格 SLO(ttft≤10s) 仍为 0，因多会话长 prefill 排队严重，需调度层优化。

### 9.4 B 场景 Sdec 扫描与阶段计时
B=(P=1K,D=16K)，B=4，M=128，32 线程：
| Sdec | U_F ms/tok | U_S ms/tok | U_S/U_F | Prefill ms | Decode ms | Reduce ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12.57 | 14.53 | 1.156× | 702.8 | 539.7 | 0.1 |
| 2 | 12.98 | 14.75 | 1.137× | 704.6 | 598.6 | 0.1 |
| **4** | 11.83 | **12.34** | **1.043×** | 671.5 | 318.3 | 0.1 |
| 8 | 12.67 | 13.12 | 1.036× | 682.8 | 355.6 | 0.1 |
| 10 | 11.89 | 14.00 | 1.177× | 686.9 | 459.5 | 0.2 |

- Sdec=4/8 将 Decode 阶段 540→318–356ms，U_S/U_F 差距由 ~16% 降至 ~4%；默认 Sdec 已改为 `min(nth/Dcnt, 4)`。
- 剩余 4% 主要来自 Prefill 阶段（~672–705ms，占阶段 ~68%，Sdec 变化时基本不变）及阶段 barrier；Reduce 可忽略。B 场景不再主要归因于 Decode 并行不足。

### 9.5 7B 4K/16K 长历史性能（U_N vs U_S）
| 上下文 | M | U_N ms/tok | U_S ms/tok | 加速 |
|---:|---:|---:|---:|---:|
| 4K | 64 | 53.14 | 23.28 | 2.28× |
| 4K | 128 | 32.50 | 19.77 | 1.64× |
| 16K | 64 | 154.69 | 42.85 | 3.61× |
| 16K | 128 | 87.81 | 37.84 | 2.32× |

跨模型长历史收益成立；7B 长上下文 PPL/任务正确性与 G=6（Qwen2.5-1.5B）长历史验证仍为后续工作。
