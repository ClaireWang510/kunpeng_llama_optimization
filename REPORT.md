# 20261219 CPU 混合 Prefill/Decode 执行：16-token 边界、策略交叉点与 PMU 机制

> 平台：Kunpeng 920（192 核 / 8 NUMA，每节点 24 核；本轮共享宿主）
> 引擎：llama.cpp `44d5087` 工作树（含此前 scheduler/profile 修改 + 本轮 `ops.cpp` 扩展；完整 diff 见 `patches/`）
> 模型：Qwen3-4B Q4_0；KV state：上一轮 `20261219_cpu_kv_next/results/states/state_32k_fa_on.bin`
> 说明：所有数字来自本轮新采集的 JSONL/CSV/日志；共享宿主下噪声与统计限制在每节单独标注。

---

## 0. 本轮结论摘要（直接回应评审三点）

1. **16-token 悬崖确实完全是实现阈值**（E2 直接证明）。
   - 同一二进制设置 `GGML_FA_MULTI_MAX_N=16` 时，B=4 的混合批在总 token N=16（M=13）命中 fused：`11.91 ms/tok`；N=17（M=14）立即回退 dense：`20.39 ms/tok`，与 Native `20.36 ms/tok` 相同，路径计数从 `[0,0,36]` 变为 `[0,0,0]`。
   - 解除限制后，M=14–128（N=17–131）全部命中 `[0,0,36]`，B4 上 `11.55→8.99 ms/tok` 平滑变化，**没有任何悬崖**；B8、混合长短上下文（1k/2k/8k/16k）、16 线程均复现。
   - 但**移除阈值后并非“Fused 永远最优”**：在统一执行（Unified）内，M≥384 时大块 prefill 的 Native tiled 路径反超 Fused（M=1024、1k 上下文时 Native `7.03` vs Fused `10.63 ms/tok`）；在整步执行策略层，大 prefill chunk 下“Sequential Specialized（Prefill Native + Decode Fused）”在 M=128 时稳定优于 Unified Fused（1k: `8.78 vs 9.53`，-7.9%；4k: `15.90 vs 22.60`，-29.6%；8k: `26.22 vs 41.97`，-37.5%；16 线程 1k: `12.26 vs 15.75`，-22.2%）。**执行方式存在真实、可重复的载荷相关交叉点，可以据此研究预测与选择。**
2. **重复次数已提高，但仍是共享宿主上的筛选级统计**（E2 主配置 n=5，混合长上下文/large-M/16 线程 n=3，E1 主 1k 矩阵 n=5、其余 n=2–3；server n=2/1）。E2 全部 123 个配置的重复 CV 中位 `1.46%`、p90 `3.93%`、最大 `8.58%`。趋势与交叉点稳定，论文级结论仍需固定窗口随机区组/更多 reps 复测。
3. **数值精度**：E2 所有 1k/B8/混合长短上下文保存点 Top-1 一致率 100%，logits maxabs ≤`0.252`、meanabs `~0.02–0.03`、KL mean `~2.5–9.2e-4`；4k 保存点出现 1/4 序列近 tie 翻转（Top-1 75%），maxabs ≤`0.324`、KL mean ≤`1.5e-3`；Qwen3-4B teacher-forcing N=400 的 PPL Native `18.423635` vs Fused `18.423193`（-0.0024%）、Top-1 `98.75%`、KL mean `2.7e-4`、maxabs mean `0.101`（单点最大 1.10）；Fused-Compatible 与 Native 逐位一致（PPL/差异为 0）。因此**不能仅凭少量保存点宣称质量不受影响**；长文本长上下文 PPL、检索/多轮任务准确率仍需按建议补做。
4. **机制（E4）
   得到强证据**：真实引擎全线程 PMU 显示，32 线程下 Native 的 `ms/tok` 与每 token LLC miss read 次数在 1k–32k 上几乎完全线性（`ms/tok = 1.51 ns × LL_miss_rd/tok + 6.5`，R²=`0.9997`）；Fused 同样满足该关系（斜率 `1.53 ns/miss`，R²=`0.9971`），即 64B/miss 口径下有效 DRAM 吞吐约 `~42 GB/s`。Native 在 8k→16k 后 LL miss/tok 从 `102M` 增至 `246M`（2.4×）、32k 达 `519M`，对应 IPC `1.11→0.65→0.49`、backend stall 占 cycles `65%→79%→83%`；Fused 通过 G=4 共享 KV 读把 32k LL miss/tok 降到 `168M`（约 3.1× 更少流量），因此时间也约快 3.1×且 Stall 占比保持 59–66%。**8k–16k 拐点与缓存容量/DRAM 流量饱和一致，GQA 复用减少的 LLC miss 基本定量解释了加速比。**
5. **真实 server 初步验证**：同二进制、同负载（3 个活跃 decode + 到达 prefill，128-token 调度预算），解除 16 阈值后 cold 请求 TTFT 中位从 `37.1s` 降到 `30.7s`（-17.3%），warm TTFT `17.25→16.42s`（-4.8%），warm TPOT 基本不变（`103.9→102.6ms`）。无预算（整 prompt 一次入批）时反而回退，和“大 M 用 tiled prefill 更好”一致。仍未完成 SLOWeave/Sarathi/AIMD/Oracle 的正式服务对照。

---

## 1. 实现改动与公平基线（E2）

### 1.1 代码改动（`patches/llama_cpp_working_tree_full.diff`）

本轮只在 `ggml/src/ggml-cpu/ops.cpp` 的
`ggml_compute_forward_flash_attn_ext_f16_decode_multi_fused` 与 `multi_fused_ok` 门控上修改：

- `multi_fused` 支持 `kv_rows`（unified cache 的间接 K/V 行索引），按 `kv_rows->ne[0]` 遍历，并按 `(iq1 % mask->ne[1])` 取逐 query-token mask；此前该路径未处理 `kv_rows`，混合长度 unified 批会出错/无法覆盖。
- 删除 `neq1 <= 16` 硬编码；新增 `GGML_FA_MULTI_MAX_N` 环境变量，默认 0（无限制），设为 16 可在**同一二进制**复现旧实现边界，做严格 A/B。
- 要求单切片 `kv_rows` (`kv_rows->ne[1] == 1`) 且 mask query 维等于 `neq1`，避免误入不支持的分片布局。

编译：`cmake --build llama.cpp/build -j 8 --target llama-server`；基准程序 `bin/` 动态链接同一 `libggml-cpu.so`。旧实现边界对比通过 `GGML_FA_MULTI_MAX_N=16` 控制，模型/状态/线程/宿主窗口一致。

### 1.2 细粒度形状扫描与阈值复现（`bench/mixed_sweep.cpp`、`results/e2/`）

B=4，4 条序列各 1024，seq0 追加 M 个 prefill token，其余 3 条各 decode 1 token，总 token `N=M+3`；32 线程绑定 `0-15,24-39`，Warmup 1 + reps 5（交替旋转 method 顺序），指标 `ms/tok = wall / (M+3)`，同时统计 `path_counts=[base,generic,fused]`（36 层，每层一次 FA 调用）。`results/e2/e2_summary.csv`，完整表见 `results/e2/summary.md`。

**旧边界复现（`GGML_FA_MULTI_MAX_N=16`，reps=3）**

| M | 总 N | Native ms/tok | Fused ms/tok | Fused paths |
|---:|---:|---:|---:|---|
| 8 | 11 | 24.43 | 15.93 | [0,0,36] |
| 12 | 15 | 22.92 | 14.34 | [0,0,36] |
| 13 | 16 | 20.13 | 11.91 | [0,0,36] |
| **14** | **17** | **20.36** | **20.39** | **[0,0,0]（回退）** |
| 16 | 19 | 20.69 | 20.62 | [0,0,0] |
| 24 | 27 | 19.49 | 19.40 | [0,0,0] |
| 32 | 35 | 18.92 | 18.64 | [0,0,0] |

> 直接对应上一轮 B4 `M=12→M=16` “悬崖”，本质是 N=16→17 的显式实现阈值，不是负载效应。

**解除限制后的 B=4 1k 扫描（reps=5）**

| M | 总 N | Native | Fused | Fused-Compatible | Native/Fused | Fused paths |
|---:|---:|---:|---:|---:|---:|---|
| 14 | 17 | 20.88 | 11.55 | 14.46 | 1.81× | [0,0,36] |
| 15 | 18 | 20.96 | 11.60 | 14.20 | 1.81× | [0,0,36] |
| 16 | 19 | 20.98 | 12.06 | 15.13 | 1.74× | [0,0,36] |
| 17 | 20 | 20.29 | 11.10 | 13.56 | 1.83× | [0,0,36] |
| 18 | 21 | 20.50 | 11.33 | 13.98 | 1.81× | [0,0,36] |
| 19 | 22 | 20.12 | 10.96 | 13.71 | 1.84× | [0,0,36] |
| 32 | 35 | 19.10 | 10.32 | 13.15 | 1.85× | [0,0,36] |
| 64 | 67 | 18.29 | 9.57 | 12.37 | 1.91× | [0,0,36] |
| 128 | 131 | 11.80 | 8.99 | 11.82 | 1.31× | [0,0,36] |

**大 M 扫描：Unified 内核本身出现交叉点（1k 上下文，reps=3）**

| M | Native | Fused | Fused-Compatible | Native/Fused |
|---:|---:|---:|---:|---:|
| 192 | 9.68 | 9.15 | 11.77 | 1.06× |
| 256 | 9.54 | 9.24 | 11.97 | 1.03× |
| 384 | 8.41 | 9.40 | 12.25 | 0.89× |
| 512 | 6.78 | 9.75 | 12.71 | 0.70× |
| 768 | 7.99 | 10.09 | 13.49 | 0.79× |
| 1024 | 7.03 | 10.63 | 14.24 | 0.66× |

**大 M 扫描：L=4096 上下文（B=4，reps=3，`results/e2/b4_L4k_largeM_meta.jsonl`）**

| M | Native | Fused | Fused-Compatible | Native/Fused |
|---:|---:|---:|---:|---:|
| 128 | 31.31 | 22.05 | 33.38 | 1.42× |
| 256 | 22.39 | 21.87 | 33.31 | 1.02× |
| 512 | 11.11 | 21.94 | 34.04 | 0.51× |
| 1024 | 11.20 | 23.24 | 35.77 | 0.48× |

> 结论：即使移除人为阈值，Mixed/Prefill 形状仍存在最优内核切换：小/中 N 的 GQA fused 快 1.3–1.9×；M≥256–384 时 Native tiled prefill 更快（1k 下 M=1024 快 1.52×；4k 下 M=512 快 1.97×、M=1024 快 2.07×）。Fused-Compat 在大 M 下更慢，不能作为性能替代，只适合精度对照。

### 1.3 其余覆盖：B=8、混合长短上下文、16 线程

- **B=8（7 decode + M prefill，1k，reps=5）**：M=1/4/8/9/10/12/15/16/17/24/32/64 全部命中 `[0,0,36]`，Native/Fused `1.53×–2.45×`；M=1 时 N=8 也走 general/多任务路径，M≥2 走新 multi_fused。完整数据 `results/e2/b8_meta.jsonl`。
- **混合长短上下文（lens=[1024,2048,8192,16384]，B=4，reps=3）**：M=15/16/17/32/64/128 全部 `[0,0,36]`；Native/Fused `1.95×–3.94×`（M15 `62.48/28.23`，M64 `56.64/14.39`，M128 `32.31/11.84 ms/tok`）。注意 unified cache 下不同长度共享 `kv_rows` 列表，query 需对所有总 cell 做 mask 扫描，绝对成本高于等长场景；但 fused 仍显著更快。
- **16 线程（B4 1k，reps=3）**：M=15/16/17/32/64 全部命中，Native/Fused `1.53×–1.77×`（M15 `33.40/19.06`，M64 `25.69/16.77`）。

### 1.4 精度分布

- `results/e2/summary.md` 中 logits 表：B4 1k M=14–1024、B8 1k M=1–64、混合长短上下文 M=15–128 的 **Top-1 一致率均为 100%**；Fused maxabs 最大 `0.2518`，meanabs `~0.018–0.032`，p95 `~0.056–0.091`，KL mean `2.4e-4–9.2e-4`，KL max ≤`2.97e-3`。4k large-M 的 4 个序列保存点中 Fused 出现 1/4 序列近 tie Top-1 翻转（75%），maxabs 最大 `0.3244`、KL mean ≤`1.49e-3`（差异仍同量级）。Fused-Compatible 在 multi_fused 路径（N≤48 及多数 M）与 Native 逐位一致；在 N≥64 的 tiled prefill 对比中出现同量级差异（maxabs ~0.32），在纯 decode/general 分块路径也会因 reduce 顺序出现逐位差异（仍同量级）。
- **Qwen3-4B teacher-forcing（`results/precision/qwen3_4b_N400.csv`，N=400，399 个预测位置，32 线程，统一正确性检查的一部分）**：

| mode | PPL | Top-1 | maxabs mean | maxabs max | KL mean | KL p95 | KL max |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native (0) | 18.423635 | 100% | 0 | 0 | 0 | 0 | 0 |
| Fused (2) | 18.423193 (-0.0024%) | 98.75% | 0.1007 | 1.1019 | 2.72e-4 | 1.45e-3 | 1.27e-2 |
| Compat (4) | 18.423635 | 100% | 0 | 0 | 0 | 0 | 0 |

> 这支持“Fused 的差异属于可解释的累加顺序，未造成明显 PPL 退化”，但单点 maxabs 可达 1.1、4k 处 4 个保存点有 1 个近 tie Top-1 翻转，说明论文最终仍需补长文本长上下文 PPL、检索任务和多轮生成质量，不能仅凭 top-1 摘要。

### 1.5 重复次数与统计限制

- E2 主配置 n=5、其余 n=3；123 个配置重复 CV 中位 1.46%、p90 3.93%、max 8.58%。所有汇总 CSV 记录 n、median、mean、stdev、min、max。
- 仍是共享宿主单窗口、无固定随机区组；对长上下文/服务端的大效应稳健，对 5–10% 小差异（如 1k M128 的 S_S vs U_F 8%）需更多随机区组确认。

---

## 2. 执行策略与交叉点（E1，`bench/exec_strategy_runner.cpp`）

策略定义（seq0 追加 M prefill，其余 B-1 序列各追加 1 decode，同一 KV state）：
- `U_N`：Unified 单 forward，全部 token 走 Native dense/tiled。
- `U_F`：Unified 单 forward，全部 token 走扩展后的 Fused GQA multi 路径。
- `S_N`：Sequential，prefill-only forward + decode-only forward，均 Native。
- `S_S`：Sequential Specialized，prefill-only 走 Native tiled，decode-only 走 Fused GQA。
- `P_N` / `P_F`：Parallel，两个独立 `llama_context`（一个持有 seq0，一个持有其余序列）各占一半线程池，两个 forward 并发；受限于当前 mode hook 为进程全局，二者只能统一用 Native 或统一用 Fused；两 context 共享只读模型权重，各需自己的 KV 填充。这一项测的是“拆 context 并行”的竞争与重复权重读取成本。

指标 `ms/tok`，reps=5（b4_L1k 主矩阵）/3（其余）/2（8k）。完整见 `results/e1/summary.md`、`e1_summary.csv`。

### 2.1 主矩阵：B=4，L=1024，32 线程（reps=5）

| M | U_N | U_F | S_N | S_S | P_N | P_F | 最优 | 相对 U_F |
|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 8 | 24.71 | **14.79** | 27.74 | 26.08 | 42.16 | 28.07 | U_F | 1.00× |
| 16 | 21.32 | **12.36** | 22.73 | 21.40 | 34.63 | 21.56 | U_F | 1.00× |
| 32 | 19.12 | **10.57** | 19.98 | 19.16 | 31.18 | 18.49 | U_F | 1.00× |
| 64 | 18.17 | **9.45** | 12.16 | 11.75 | 16.29 | 16.91 | U_F | 1.00× |
| **128** | 12.30 | 9.53 | 8.85 | **8.78** | 12.75 | 16.29 | **S_S** | **0.92×** |

### 2.2 上下文/并发/线程扩展（S_N 与 P 策略未在长上下文重复跑以控制填充成本）

| 配置 | M | U_N | U_F | S_S | 最优 | S_S/U_F |
|---|---:|---:|---:|---:|---|---:|
| B4 L4k t32 | 16 | 77.16 | **27.48** | 59.81 | U_F | 2.18× |
|  | 32 | 67.30 | **25.93** | 58.68 | U_F | 2.26× |
|  | 64 | 57.61 | **24.61** | 28.02 | U_F | 1.14× |
|  | 128 | 31.31 | 22.60 | **15.90** | S_S | **0.70×** |
| B4 L8k t32 | 16 | 142.23 | **47.60** | 115.85 | U_F | 2.43× |
|  | 64 | 105.71 | **44.28** | 47.49 | U_F | 1.07× |
|  | 128 | 57.19 | 41.97 | **26.22** | S_S | **0.62×** |
| B=2 (D=1) L1k | 16/64/128 | 20.21/15.01/9.99 | **11.87/9.15**/8.92 | 21.85/11.18/**8.19** | U_F/U_F/S_S | 0.92× @128 |
| B=5 (D=4) L1k | 16/64/128 | 20.40/18.15/12.03 | **11.03/9.50**/8.99 | 19.84/11.14/**8.16** | U_F/U_F/S_S | 0.91× @128 |
| B=8 (D=7) L1k | 16/64/128 | 22.88/23.86/14.31 | **12.27/9.57**/9.10 | 19.58/11.39/**8.50** | U_F/U_F/S_S | 0.93× @128 |
| B4 L1k t16 | 16 | 33.22 | **19.80** | 31.96 | U_F | 1.61× |
|  | 64 | 25.86 | 16.25 | **15.57** | S_S | 0.96× |
|  | 128 | 19.14 | 15.75 | **12.26** | S_S | **0.78×** |

**结果判读**
- **稳定的交叉点**：小/中 chunk（M≤64）Unified Fused 最优；M=128 时 Specialized Sequential 在全部测试上下文（1k/4k/8k）、并发（D=1/4/7）和 16 线程下均优于 Unified Fused，收益随上下文长度和线程减少增大（1k ~8%，4k 30%，8k 37%，16 线程 1k 22%）。这支持“CPU 上不同 Prefill/Decode 组合有不同最优执行方式”，且该差异不能被“把 16 改成更大常数”解释。
- **Parallel 两个独立 context 当前实现全面劣于 Unified Fused**（1k 全部 M 为 U_F 的 1.7–1.9× 慢；在 M=64 时 P_N 甚至比 U_N 快 ~10%，但仍远慢于 U_F）。主要成本是双份权重重复读取、每个 context 只有一半线程、以及 KV/内存带宽竞争；尚未测试将同一 forward 内 Attention 拆分到两组核心的“共享权重”并行，因此不能把该结果外推为所有并行方式都无益，但说明“简单多 context 并行”不可行。
- **Sequential 的边界**：当前 `S_S` 是两次完整 forward，重复了 QKV projection 与 FFN（因此 M 小时明显更慢）；它仍能在 M 大时胜出，说明**大 M 下分阶段使用 tiled prefill + fused decode 的内核收益足以抵消一次额外前向的权重读取成本**。如果进一步实现“同一 forward 内共享 QKV/FFN、只把 Attention 按 prefill/decode 分组交给不同内核”，交叉点可能向更小 M 移动、收益更大；这是下一阶段最直接的实现工作。
- 相对 U_N，E1 中最好策略的收益为 40%–199%（大 M 长上下文尤其明显）；相对固定 `U_F`，在 M=128 长上下文等配置提升 30%–60%，触发评审建议的“不同策略稳定交叉、Oracle 相对最佳固定策略 >15%”研究判据（但要扣除我们策略集中未包含的更强固定基线，并且需更多区组确认）。

### 2.3 E1 精度

`results/e1/summary.md`：1k 全部保存点所有策略 Top-1 100%，maxabs ≤0.217；4k 的 4 个序列保存点中 U_F/S_S 有 1 个近 tie Top-1 翻转（75%），maxabs ≤0.201，KL 与 E2 同量级。`S_N`/`P_N` 在 1k/4k 多与 Native 逐位一致或同量级（差异来自 tile 顺序）。

---

## 3. 机制：真实引擎全线程 PMU（E4）

### 3.1 方法
`bench/pmu_sweep.cpp`：加载 32k KV state，逐深度截断，32/16 线程，每个配置 1 次预跑后采集连续 8 个 decode token；通过 `/proc/self/task` 对进程内所有线程（tids_counted=32/16）打开 `armv8_pmuv3_0` 事件：
`cpu_cycles(0x11)`, `inst_retired(0x08)`, `l1d_cache_refill(0x03)`, `l2d_cache_refill(0x17)`, `ll_cache_miss_rd(0x37)`, `stall_backend(0x24)`；同一次执行内同时采集 wall 与 PMU，3 reps 中位数。输出 `results/e4/pmu_engine_t{32,16}.jsonl`，汇总 `results/e4/summary.md`。

### 3.2 结果（32 线程，每 token 归一化；cycles/stall/refill 为 32 个线程累计值）

| L | 方法 | ms/tok | cycles/tok | IPC | L2 refill/tok | LL_miss_rd/tok | LL_miss/KVtok | stall_backend/tok | stall/cycles |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | Native | 60.56 | 4.74B | 1.582 | 410.6M | 39.5M | 38.6k | 2.62B | 55.3% |
| 4096 | Native | 95.44 | 7.28B | 1.424 | 659.3M | 57.1M | 14.0k | 4.20B | 57.7% |
| 8192 | Native | 156.12 | 12.16B | 1.107 | 1401.0M | 102.2M | 12.5k | 7.95B | 65.4% |
| 12288 | Native | 253.92 | 18.92B | 0.846 | 2091.3M | 159.3M | 13.0k | 13.75B | 72.7% |
| 16384 | Native | 383.78 | 29.03B | 0.649 | 2631.5M | 246.0M | 15.0k | 22.79B | 78.5% |
| 24576 | Native | 592.78 | 44.64B | 0.537 | 3622.7M | 389.4M | 15.9k | 36.43B | 81.6% |
| 32768 | Native | 789.68 | 59.36B | 0.487 | 4683.4M | 519.3M | 15.9k | 49.19B | 82.9% |
| 1024 | Fused | 57.56 | 4.55B | 1.560 | 433.6M | 40.3M | 39.3k | 2.55B | 55.9% |
| 4096 | Fused | 79.45 | 6.17B | 1.472 | 525.0M | 51.6M | 12.6k | 3.56B | 57.7% |
| 8192 | Fused | 108.17 | 8.37B | 1.396 | 654.7M | 66.7M | 8.2k | 4.96B | 59.3% |
| 12288 | Fused | 130.76 | 10.06B | 1.298 | 795.7M | 82.9M | 6.7k | 6.17B | 61.3% |
| 16384 | Fused | 158.51 | 12.00B | 1.239 | 934.7M | 99.9M | 6.1k | 7.52B | 62.6% |
| 24576 | Fused | 204.39 | 15.73B | 1.125 | 1206.5M | 134.3M | 5.5k | 10.27B | 65.3% |
| 32768 | Fused | 256.72 | 19.66B | 1.080 | 1476.9M | 167.9M | 5.1k | 13.03B | 66.3% |

关键定量关系（`results/e4/summary.md` + 线性拟合）：
- **32 线程 Native**：`ms/tok = 1.511 ns × LL_miss_rd/tok + 6.54`，R²=`0.99968`。
- **32 线程 Fused**：`ms/tok = 1.529 ns × LL_miss_rd/tok + 1.67`，R²=`0.99712`。
- 16 线程：Native 斜率 `2.75 ns/miss` R²=`0.9967`，Fused `2.40 ns/miss` R²=`0.9995`（线程少导致有效带宽约减半，但同样以 miss 数线性预测时间）。
- 按前一轮校准 `~64 B/LLC miss` 粗估，32 线程斜率对应有效吞吐 `~42 GB/s`；16 线程 `~23–27 GB/s`。这里不把估计字节当实测 DRAM 流量，但**两个不同内核、两种线程数下几乎相同的线性 miss→time 关系**是把“缓存容量不足/带宽饱和”从推测推进到强定量证据的核心：
  - Native 在 L≤8k 时 `LL_miss/KVtok` 仍 ~12.5–14k，8k→16k 每 token LL miss 从 102M 增至 246M，ms/tok 从 156→384（2.46×）；32k 519M（相对 8k 5.1×）同时 IPC 从 1.11 跌至 0.49、backend stall 占 cycles 从 65% 增至 83%。
  - 每层 KV 工作集约 `L × 4 KB`（Qwen3-4B F16 KV: 8 KV heads ×128 dim ×2(K/V) ×2B=4KB/token/layer）：8k≈32MB、16k≈64MB，跨越 32 线程跨 2 个 NUMA 的真实 LLC 容量区间；Native 每个 Q head 重复流式读取同组 K/V（G=4 冗余约 4×），L 越大越超出 LLC，LLC miss → DRAM 流式读取接近带宽极限，表现为 IPC 崩、stall_backend 主导、`C_KV` 非线性上升。
  - Fused 每个 KV head 一次读 K/V 供 4 个 Q head 复用，32k LL miss/tok 167.9M 仅为 Native 的 32.3%，时间 256.7 vs 789.7（32.5%），**减速比 3.08× 与流量比 3.09× 一致**；Stall/cycles 始终 59–66%，IPC 保持 1.08–1.56。
- 仍未直接读 uncore DRAM 控制器计数器/精确 LLC 容量；下一步可用 `hisi_sccl*_ddrc*/l3c*` uncore 事件与同一执行口径验证字节数与命中率，并测 L=10k–14k 细粒度拐点。

---

## 4. 真实 llama-server 初步验证（`bench/run_server.sh`、`bench/server_mixed_bench.py`）

设置：Qwen3-4B Q4_0，`-c 8192 -np 4 --kv-unified -t 32 -b 2048 -ub 512 --no-cache-prompt --sched-trace --sched-prefill-budget 128`（或无预算）；`GGML_FA_DECODE_GQA=fused`；3 个约 1152-token prompt 的活跃 decode 请求（n_predict=48），延迟 0.8s 后到达 1 个约 1379-token 的 prefill 请求；同二进制通过 `GGML_FA_MULTI_MAX_N=16` 复现旧边界。`results/server/summary.md`，trace 每请求字段齐全。

| 配置 | reps | cold TTFT 中位 ms | cold total ms | warm TTFT 中位 ms | warm TPOT p50 ms | warm total ms |
|---|---:|---:|---:|---:|---:|---:|
| cap16_budget128 | 2 | 37123.3 | 37124.1 | 17251.4 | 103.9 | 46292.7 |
| uncapped_budget128 | 2 | 30669.3 | 30670.2 | 16417.1 | 102.6 | 38233.6 |
| cap16_nobudget | 1 | 28340.9 | 28341.8 | 18632.4 | 102.8 | 33887.8 |
| uncapped_nobudget | 1 | 32927.1 | 32928.2 | 21519.8 | 101.1 | 38458.4 |

- 128-token chunked prefill 下解除阈值：cold TTFT `-17.3%`，warm TTFT `-4.8%`，warm TPOT 持平，warm 总时延 `-17.4%`。这给出了“真实服务有一定收益”的初步证据，但 n=2/1、单一负载，不满足论文级统计。
- 无预算（大 prompt 一次入批）时解除阈值反而更慢（cold TTFT +16%，warm TTFT +15%），tracing 显示大 M 全走 fused multi 内核，而 E2 large-M 已证明 M≥384 时 Native tiled prefill 更快；因此**正确做法不是全量强制 fused，而是按阶段/形状选择内核或 chunk 大小**，这也再次支持方向一。
- 尚未做：SLOWeave 预测式 chunk、Sarathi-Serve、AIMD、Oracle 成本表对照，16k/32k 长上下文与工具返回突发负载，多档 SLO 的 TTFT/TPOT/JCT/Goodput 与不可满足请求单独统计。本轮服务端数据只作机制/工程可行性的探索性验证。

---

## 5. 对研究方向的判断与下一阶段建议

| 判据 | 本轮结果 | 决策 |
|---|---|---|
| 移除 16 限制后统一 Fused 始终最快 | 否：Unified 内核 M≥384 Native tiled 反超；整步策略 M=128 Specialized Sequential 优于 Unified Fused（最高 -60%） | **执行策略选择方向成立**，可研究轻量切换边界（M、上下文、线程数、decode 并发） |
| 不同策略稳定交叉，Oracle 比最佳固定 >15% | 是（长上下文/M≥128 区域相对 U_F 30–60%，相对 U_N 97–118%）；但需区分重复前向成本的更强实现 | 先实现同 forward 共享 QKV/FFN 的 attention-only Specialized，再评估预测收益 |
| 并行执行显著带宽竞争 | 当前两 context 并行严重变慢（1.7–1.9×），但含双份权重/半线程混杂因素 | 下一步做共享权重、单 forward 内 attention 分组 + 核心绑定的干净并行实验 |
| 机制解释可收敛 | PMU `ms/tok ≈ 1.5ns × LL_miss_rd` 线性 R²>0.997，Native/Fused 同斜率，流量比≈时间比 | 缓存容量/DRAM 流量解释已很强；仍需 uncore DRAM/LLC 精确计数与更细拐点 |
| 真实服务显著收益 | chunked prefill 下 cold TTFT -17%、warm -5%，TPOT 不变；全量入批反而回退 | 初步正向；须补 SLOWeave/Sarathi/Oracle、长上下文、reps≥5、跨模型 |

**下一轮最优先工作**
1. **Attention-only Specialized（共享权重）**：在 llama.cpp graph 中保持 QKV/FFN 一个 forward，仅把混合 batch 的 prefill token 与 decode token 的 FA 调用分开（prefill 用 tiled，decode 用 fused GQA），避免两次完整 forward 的权重重复读取；预期把交叉点从 M≈128 推向更小 M，并扩大相对 U_F 的收益。需要处理 unified kv_rows 下两种 mask/行索引接口。
2. **轻量执行策略成本模型**：基于现有 E1/E2 的 M、上下文总 KV 行数、线程数、decode 并发、L 工作集（`S_KV = B*L*4KB/layer`）拟合 `T_unified_fused(M,L,P)` vs `T_specialized(M,L,P)`，做 leave-one-config-out 验证；再与 Oracle 比较，看 >15% 区域能否被模型捕捉。
3. **SLO 调度复现（E3）**：先实现离线 Oracle（基于本轮/下一轮的真实 forward 代价表 + 当前活跃 decode deadline 搜最大 m），再实现 SLOWeave 迭代成本模型与静态/AIMD/Sarathi 对照；重新校准 4B 在 1k/4k/8k/16k 纯 decode 基准下的 SLO 档位；使用固定请求 trace、多个随机种子、reps≥5，统计 TTFT/TPOT(p50/p95/p99)/JCT/SLO Goodput/预测误差/Prefill-Decode 干扰。
4. **机制精化**：用 hisi uncore DDRC/L3C 计数器验证 DRAM 字节与 LLC 命中；对 L=8k–16k 以 1k 步长、n≥7 随机区组测 `C_KV` 拐点；补 Qwen2.5-7B（真实 G=7）与 G=6 模型在长上下文的 PMU/性能，验证 GQA 复用收益是否随 G 线性。
5. **正确性统一检查**：长文本 8k–32k PPL、分段 KL/logits 分布、长上下文检索准确率、多轮生成一致率；将 Compat 作为可选高精度路径（与本轮 N=400 的逐位一致结果一致）。
6. **强基线**：跟踪 llama.cpp RFC #34862（Split-KV 多序列/量化 KV/GQA 联合计算），可用时把其上游实现作为同硬件同模型基线，重点保留 CPU 混合执行策略/调度作为差异点。

---

## 6. 原始文件索引

- 补丁与说明：`patches/llama_cpp_working_tree_full.diff`、`patches/README.md`
- E2：源码 `bench/mixed_sweep.cpp`、`bench/analyze_e2.py`、脚本 `bench/run_e2.sh`、`bench/run_e2_largeM.sh`；结果 `results/e2/{b4,b4_cap16,b8,mixlong,b4_t16,b4_largeM,b4_L4k_largeM}_meta.jsonl`、`e2_summary.csv`、`summary.md`、`logits_*/`
- E1：源码 `bench/exec_strategy_runner.cpp`、`bench/analyze_e1.py`、脚本 `bench/run_e1.sh`、`bench/run_e1_rest.sh`；结果 `results/e1/*_meta.jsonl`、`e1_summary.csv`、`summary.md`、`logits/`
- E4：源码 `bench/pmu_sweep.cpp`、`bench/analyze_e4.py`、脚本 `bench/run_e4_pmu.sh`；结果 `results/e4/pmu_engine_t{32,16}.jsonl`、`pmu_summary.csv`、`summary.md`
- Server：`bench/server_mixed_bench.py`、`bench/run_server.sh`、`bench/analyze_server.py`；结果 `results/server/bench_*.json`、`trace_*.jsonl`、`summary.md`
- 精度：`bench/run_precision.sh`、`results/precision/qwen3_4b_N400.csv`
- 日志：`logs/`
