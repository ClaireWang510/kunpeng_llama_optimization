# 第二轮：面向混合 Prefill/Decode 的 CPU Attention 数据复用与阶段感知执行

> 承接 `REPORT.md` 与评审意见。实验目录仍为本目录；本轮新增代码/脚本/结果均在其中。
> 平台：Kunpeng 920（192 核 / 8 NUMA；共享宿主，32 线程绑定 `0-15,24-39`）；Qwen3-4B Q4_0。
> 引擎：llama.cpp `44d5087` + 工作树补丁（本轮完整 diff 已更新到 `patches/llama_cpp_working_tree_full.diff`）。

---

## 0. 本轮结论摘要

1. **修正上一轮 Oracle 判据**：上一轮把“单配置 S_S 相对 U_F 30–60%”误写为 Oracle 判据触发，确实不严谨。按完整矩阵累计重新核对：旧 E1 上简单规则 `S_S if M>=128 else U_F` 已接近逐配置 Oracle；本轮新增真正的单 Forward Specialized 后，在 1k/4k 等历史长度矩阵上**单一固定策略 `U_S`（或 `U_SP`）与逐配置 Oracle 的累计耗时只差 0.08%–0.9%**。因此目前**不支持“需要复杂预测器/动态调度”**，而应把重点转向阶段感知 Attention Kernel 本身。
2. **实现并验证单 Forward Specialized（U_S/U_SP）**：在同一个 FA 算子内，prefill token 调用原有 Native tiled 内核（Token 维度复用），decode token 调用 Fused GQA 内核（Head 维度复用），共享同一 forward 的 QKV/FFN（避免 S_S 的两次完整前向）。结果：
   - 1k/B=4/M=32..384：U_S 比 U_F 快 **7%–28%**，比 S_S 快 **8%–35%**，且 M≥32 几乎全面最优；M=16 附近 U_F 仍略优（需要更细边界）。
   - 4k/B=4：M=32..192 U_S 最优（相对 U_F 快 17%–44%）；M=256 时 S_S 略优于 U_S（10.71 vs 11.56 ms/tok），原因与 U_S 内 decode 子阶段没有 KV-split、线程利用不足有关，是待优化点。
   - **相同 M 改变 Prefill/Decode 历史长度会改变最优策略**：M=64–192 时，长 Decode 历史/短 Prefill 历史（B: P=1k,D=16k）U_S/U_F 为 0.99–1.16（M=128 时 U_F 更快），而长 Prefill 历史（C/D: P=16k）U_S/U_F 为 **0.29–0.40**（U_S 快 2.5–3.4×）。这直接支持“KV 工作集/阶段历史感知执行”的 RQ1。
3. **修正 Server 实验**：用每请求收到 8 个 decode token 的事件同步替代固定 0.8s 等待；增加 `[AGENTSTEP]` 日志记录每步 prompt/decode token、batch、ubatch、内核路径。日志确认 cold 请求到达前存在 decode-only 步骤 `step_prompt=0, step_decode=3`，cold 到达后为混合批 `step_prompt=128, step_decode=3, batch=131`，cap16 路径 `[0,0,0]`、uncapped 路径 `[0,0,36]`。
   - 修正后 128-token 预算：uncapped 相对 cap16 cold TTFT 中位 `8.41→6.79s`（-19.3%），warm TTFT `7.25→6.85s`（-5.6%），warm ITL p50 基本不变（92.4 vs 93.5 ms）。
   - **但服务质量问题依然严重**：warm 请求每请求仍有 `~10–11` 次 >400ms 生成停顿，ITL p95 `~827–1004ms`，SLO400 达标 0/6；无预算时停顿集中为单次数秒级最大间隔（5.5–6.1s）。底层 kernel 提速没有消除生成停顿，这比 TTFT 数字更值得作为调度研究动机。
4. **Microbatch 因素确认**：大 M 实验结果依赖 `-ub`：M=1024 时 `ub=2048`（单 microbatch）Native/Fused 为 `8.02/10.10 ms/tok`（1.26×），`ub=512`（3 个 ubatch，paths=108）为 `6.99/10.22`（1.46×），`ub=128` 在 M=128（paths=72）就出现 Native 反超（`8.63/9.73`）。调度 batch 与物理 microbatch 必须分开报告。
5. **P3 2D 复用微基准**：固定 `L=16k,Q=128`，`G_tile=4,Q_tile=1` 到 `G4,Q4`：LLC miss/pair 从 `8.09` 降到 `1.68`，时间 `165.3→152.8ms`（-7.6%）；继续到 `Q8` 时 miss/pair 降到 `1.00` 但时间反向变差到 `179.3ms`（寄存器/栈溢出与计算瓶颈显现）。Token 维复用确实减少 LLC miss，但单纯扩大 Q tile 会被计算/寄存器压力限制；Native tiled prefill 的 GEMM 分块仍比当前 2D fused 原型更高效，所以 U_S 直接复用 Native tiled 作为 prefill 内核。
6. **规范性与正确性**：修复了 `multi_fused_max_n` 静态初始化竞争（C++11 线程安全 lambda 初始化）；统一 S_S 计时边界为两次 `llama_process` 调用自身耗时；新增 U_S/U_SP/U_SQ/U_SPQ 结果 logits 检查 Top-1 均 100%、maxabs ≤0.212（同前量级）。

---

## 1. Oracle 与简单规则重新核对

### 1.1 上一轮 E1 矩阵（复算结果与评审一致）

旧 E1 的 24 个配置等频回放：固定 U_F 27.777s、固定 S_S 29.319s、简单规则 `M>=128 ? S_S : U_F` 23.996s、逐配置 Oracle 23.951s；简单规则与 Oracle 累计仅差 0.19%。因此上一轮报告“Oracle 收益 >15%”应撤回；旧矩阵只支持“存在交叉点”，不支持“需要复杂动态选择”。

### 1.2 本轮 P2 矩阵（新增 U_S/U_SP 后）

P2 结果 `results/p2/`，1k 11 个 M × 策略，4k 7 个 M × 策略，reps=3；按各配置中位耗时等频汇总：

| 矩阵 | 最佳固定策略 | 最佳固定累计 ms | 逐配置 Oracle 累计 ms | Oracle 相对最佳固定 | 固定 U_S 相对 Oracle |
|---|---|---:|---:|---:|---:|
| B4 1k | U_SP | 82.00 | 81.94 | **0.08%** | 0.85% |
| B4 4k | U_S | 94.07 | 93.22 | **0.90%** | 0.91% |

Oracle 在 1k 的 11 个点中有 10 个选 U_SP/U_S（二者差异 <2%，属噪声），4k 只有 M=256 选 S_S。**结论：等长历史下，单一阶段感知策略 U_S/U_SP 已经足够接近 Oracle，不应立刻设计复杂预测器。** 但混合历史长度 B/C/D（见第 4 节）表明“用哪种固定策略”确实依赖 P/D 历史长度，而非只由 M 决定。

---

## 2. 单 Forward 阶段感知 Attention（U_S / U_SP）

### 2.1 实现（`ggml/src/ggml-cpu/ops.cpp`）

新增 `ggml_cpu_set_fa_specialized(mode, n_prefill, q_tile)` 实验 hook；在被扩展的 multi-fused FA 调用内按 token 区间分阶段（仅用于混合批单切片 `kv_rows`、GQA ratio=4、F32 Q、F16 KV）：

- **U_S（mode=3）**：`0..P-1` prefill token 通过原有 `ggml_compute_forward_flash_attn_ext_tiled(params, dst, h*N, h*N+P)` 逐 head 调用 Native tiled 内核（Token 维度 Q_TILE 复用）；barrier 后 `P..N-1` decode token 用 Fused GQA（Head=4 联合计算）。整个步骤仍是**一次 forward / 一次 FA 节点**，QKV projection、Attention 输出投影、FFN 全部共享，没有二次权重读取。
- **U_SP（mode=4）**：同上两类任务在同一算子内不插入阶段间 barrier，由线程池自然衔接（当前实现 prefill 每 head 一个任务、decode token×KV head 任务，二者负载不同，实测与 U_S 差距 <2%）。
- **U_SQ / U_SPQ（mode=1/2）**：prefill 也用实验性的 2D 融合块（Head G=4 × Query Q_TILE=q_tile，q_tile=1/2/4/8）做 Token+Head 二维复用，用于和 Native tiled 对比；结果 U_SQ 与 U_F 接近（见 2.2），说明当前手写 2D fused 块不如现有 Native tiled 的 GEMM/缓存分块。
- 共享 runtime 配置：计时边界统一为 `llama_process` 调用耗时；`multi_fused_max_n` 改为线程安全静态初始化。

### 2.2 P2 细扫结果（B=4，32 线程，reps=3，`results/p2/summary.csv` 待生成/原始 JSONL）

B4，L=1024：

| M | U_N | U_F | U_S | U_SP | U_SQ(qt=4) | S_S | 最优 | U_S/U_F |
|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 16* | 20.02* | 12.52* | 13.26* | — | 12.28* | 20.82* | U_F/U_SQ | 1.06×* |
| 32 | 17.83 | 10.39 | 9.65 | 9.63 | — | 18.56 | U_SP | 0.93× |
| 48 | 16.83 | 10.10 | 8.41 | 8.19 | — | 17.39 | U_SP | 0.83× |
| 64 | 18.13 | 9.61 | 7.53 | 7.41 | — | 11.48 | U_SP | 0.78× |
| 80 | 15.81 | 9.19 | 7.98 | 7.97 | — | 10.38 | U_SP | 0.87× |
| 96 | 14.18 | 9.08 | 7.54 | 7.58 | — | 9.52 | U_S | 0.83× |
| 112 | 12.86 | 9.05 | 7.27 | 7.12 | — | 8.99 | U_SP | 0.80× |
| 128 | 11.71 | 9.09 | 6.97 | 6.95 | 9.17 | 8.40 | U_SP | 0.77× |
| 160 | 10.81 | 8.95 | 7.13 | 7.05 | — | 7.78 | U_SP | 0.80× |
| 192 | 9.67 | 8.97 | 6.81 | 6.74 | — | 7.22 | U_SP | 0.76× |
| 256 | 9.49 | 9.07 | 6.67 | 6.70 | — | 6.72 | U_S | 0.74× |
| 384 | 8.42 | 9.26 | 6.67 | 6.66 | — | 7.30 | U_SP | 0.72× |

\* M=16 为早先 smoke（reps=1）数字，仅作边界提示；M≥32 为 P2 n=3 中位。

B4，L=4096（部分 M 含 warmup/填充成本，但各策略同场交替）：

| M | U_N | U_F | U_S | S_S | 最优 | U_S/U_F |
|---:|---:|---:|---:|---:|---|---:|
| 32 | 63.13 | 22.89 | **19.07** | 55.63 | U_S | 0.83× |
| 64 | 56.04 | 22.11 | **12.94** | 26.12 | U_S | 0.59× |
| 96 | 40.30 | 20.94 | **13.97** | 19.59 | U_S | 0.67× |
| 128 | 31.28 | 21.05 | **11.91** | 15.94 | U_S | 0.57× |
| 160 | 26.64 | 21.11 | **12.90** | 13.92 | U_S | 0.61× |
| 192 | 23.25 | 20.73 | **11.71** | 12.40 | U_S | 0.56× |
| 256 | 22.34 | 20.83 | 11.56 | **10.71** | S_S | 0.55× |

判读：
- U_S/U_SP 在所有 M≥32 的 1k 配置、所有 4k M≤192 配置最优，且相对上一轮最佳 U_F 提升 7%–44%，相对旧最佳 S_S 提升最高 ~35%。
- 单 Forward 阶段感知消除了“大 M 分开两次前向”的必要性，验证 POD-Attention 的“共享投影/FFN，仅 Attention 阶段分组”在 CPU 上收益显著。
- 4k M=256 处 S_S 略胜 U_S，原因是 U_S decode 子阶段在当前实现中每个 decode token × KV head 产生 `3×8=24` 个任务，少于 32 线程且没有 KV-split；S_S 的独立 decode forward 使用 split-KV 32 份分摊，长 KV 下更均衡。这是 U_S 内核实现的直接优化点（下一步给 decode 子阶段加 KV-split）。

---

## 3. Server 实验修正与 ITL/SLO

### 3.1 修正内容

- `bench/server_mixed_bench.py`：每个 warm 请求流式收到 `--ready-tokens 8` 个非空 content chunk 后设置独立 `asyncio.Event`；`await asyncio.gather(*[ev.wait()])` 后才发送 cold 请求；warm_predict=96。记录每请求完整 ITL 序列、ITL p50/p95/p99/max、>400ms 次数、SLO400 是否达标。
- `tools/server/server-context.cpp`：新增 `[AGENTSTEP] step_prompt=%d step_decode=%d batch_tokens=%d ubatch_cfg=%u n_tokens_arg=%d off=%d paths=...` 日志（`--sched-trace` 开启）。
- 配置：Qwen3-4B Q4_0，`-c 8192 -np 4 --kv-unified -t 32 -b 2048 -ub 512 --no-cache-prompt --sched-prefill-budget 128`（或无预算），`GGML_FA_DECODE_GQA=fused`，同二进制通过 `GGML_FA_MULTI_MAX_N=16` 复现旧边界；3 warm prompt (~512 token) + 1 cold prompt (~1042 token)。

日志验证：
- cap16_budget128：`mix_steps=32`，混合步 `step_prompt=128 step_decode=3 batch_tokens=131`，`paths=0,0,0`；
- uncapped_budget128：同样 32 个混合步，`paths=0,0,36`；
- cold 前存在 decode-only 步 `step_prompt=0 step_decode=3 batch=3`（cap16 此时走 general fused `paths=0,0,36`）。确认实验确实测到“3 条活跃 Decode + 新 Prefill 到达”的混合场景。

### 3.2 结果（`results/server/summary.md`，reps=2/1 探索性）

| 配置 | reps | cold TTFT 中位 ms | warm TTFT 中位 ms | warm ITL p50 ms | ITL p95 ms | ITL p99 ms | ITL max ms | >400ms项/请求数 | SLO400 通过请求 | warm total ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cap16_budget128 | 2 | 8409.1 | 7246.1 | 92.4 | 1003.7 | 1217.5 | 1270.4 | 68/570 (11.0/req) | 0/6 | 26442 |
| uncapped_budget128 | 2 | **6786.5** (-19.3%) | **6848.5** (-5.6%) | 93.5 | **827.0** | 1062.2 | 1114.4 | 62/570 (10.0/req) | 0/6 | 23930 (-9.5%) |
| cap16_nobudget | 1 | 5610.9 | 8707.3 | 89.9 | 95.8 | 106.6 | 5518.2 | 4/285 (1.0/req) | 0/3 | 22738 |
| uncapped_nobudget | 1 | 6176.4 | 9202.2 | 91.0 | 100.2 | 106.9 | 6079.4 | 4/285 (1.0/req) | 0/3 | 23885 |

判读：
- 修正同步后，chunked prefill 下解除 16 阈值仍带来 cold TTFT -19.3%、warm TTFT -5.6%、ITL p95 从 1004ms 降至 827ms、warm 总时延 -9.5%；方向更可信。
- **ITL 中位数 ~92ms 掩盖了每请求 10+ 次 >400ms 停顿、SLO400 通过率 0/6 的问题**；无预算时大多数 token 流畅（p95~100ms）但出现 5.5–6.1s 最大停顿。底层 kernel 提升没有解决 SLO 质量问题，这正是“执行策略 + Prefill 调度联合优化”的动机。
- 无预算时解除阈值略慢（cold TTFT +10%），与 P0 microbatch 及大 M 下 tiled prefill 更优一致。
- 当前 server 仍是 n=2/1、单一负载，不能作为论文级结论；需要多 reps/随机区组、多 SLO 档位、SLOWeave/Sarathi/Oracle 对照后再下结论。

---

## 4. 混合历史长度场景 A–D（P1）

利用保存的 16k KV state 直接 load 到各序列再截断到目标长度（避免数千秒重复填充），B=4，32 线程，M=64/128/192，策略 U_N/U_F/U_S，reps=2，`results/mixedhist/{A,B,C,D}_meta.jsonl`。

| 场景 | Prefill 历史 P | Decode 历史 D | M=64 U_F → U_S | M=128 U_F → U_S | M=192 U_F → U_S | U_S/U_F（M=128） |
|---|---:|---:|---:|---:|---:|---:|
| A | 1K | 1K | 10.10 → **7.81** | 9.64 → **7.25** | 9.30 → **7.18** | 0.75× |
| B | 1K | 16K | 17.28 → 17.18 | 14.79 → 17.14 | 12.72 → 12.81 | 1.16× |
| C | 16K | 1K | 87.46 → **26.69** | 89.25 → **26.31** | 89.74 → **26.37** | **0.29×** |
| D | 16K | 16K | 88.04 → **35.30** | 87.41 → **32.52** | 85.77 → **31.66** | **0.37×** |

- **关键发现**：同样 M（如 128），仅改变 Prefill/Decode 历史长度，最优策略相对关系发生显著变化：短 Prefill 历史 + 长 Decode 历史（B）时 U_F 与 U_S 接近甚至 U_F 在 M128 更快；长 Prefill 历史（C/D）时 U_S 比 U_F 快 2.5–3.4×。这证实最优执行不仅由 M 决定，还强依赖阶段 KV 工作集/历史长度，支持 RQ1/RQ3 的“KV 工作集感知执行/调度”。
- 机制解释：C/D 中 prefill 的 M 个 query token 在 16k 历史上共享大量 KV，Native tiled 的 Token 维复用收益远大于 Fused 的仅 Head 维复用；B 中 decode token 的 16k KV 扫描是主要成本，而 U_S 内 decode 子阶段当前没有 KV-split、仅 24 个任务，长 KV 下并行不足。两者的权衡解释了为什么简单 M 阈值不够，但仍需检验简单“历史长度+ M”规则是否足够。
- 精度：A–D × M=64/128/192 的保存 logits 对所有 U_F/U_S Top-1 一致率 100%，maxabs ≤0.212（差异同前）。
- 限制：reps=2，使用同一 16k state 内容加载到不同序列（长度/位置真实，内容相同），非真实请求分布；需扩大 reps 和真实 trace。

---

## 5. Microbatch 与调度 Batch 的区分（P0）

`bench/mixed_sweep.cpp` 固定 `--batch 4096`，改变 `--ubatch`，B=4，L=1024，reps=2，`results/microbatch/`：

| ubatch | M | Native ms/tok | Fused ms/tok | Native/Fused | Fused 路径次数 |
|---:|---:|---:|---:|---:|---|
| 2048（单 ubatch） | 192 | 9.72 | 8.84 | 1.10× | 36 |
|  | 256 | 9.49 | 8.99 | 1.06× | 36 |
|  | 384 | 8.42 | 9.05 | 0.93× | 36 |
|  | 512 | 8.27 | 9.24 | 0.89× | 36 |
|  | 1024 | 8.02 | 10.10 | 0.79× | 36 |
| 512（默认） | 128 | 11.84 | 9.00 | 1.32× | 36 |
|  | 256 | 9.59 | 8.89 | 1.08× | 36 |
|  | 384 | 8.39 | 9.06 | 0.93× | 36 |
|  | 512 | 6.69 | 9.30 | 0.72× | **72**（2 ubatch） |
|  | 1024 | 6.99 | 10.22 | 0.68× | **108**（3 ubatch） |
| 128 | 48 | 17.85 | 9.60 | 1.86× | 36 |
|  | 96 | 14.20 | 9.24 | 1.54× | 36 |
|  | 128 | 8.63 | 9.73 | **0.89×** | **72**（2 ubatch） |
|  | 256 | 8.70 | 9.77 | 0.89× | **108**（3 ubatch） |

- 纯内核交叉点即使单 ubatch 也存在：`ub=2048` 时约在 M≈256–384；Native 在 M1024 仅快 1.26×。
- 默认 ub=512 在 M≥512 发生 2–3 个 microbatch，`paths` 从 36→72→108；Native 因每个 ubatch 都能用高效 tiled prefill，而 Fused multi 每个 ubatch 重扫，优势被放大到 1.46×。
- `ub=128` 在 M=128 即发生切分，Native 提前反超（M128 Native/Fused=1.13×）；说明实际进入 Attention Kernel 的 token 数应由 microbatch 决定，调度器的 Prefill Chunk 不应直接当作 kernel 形状。后续 U_S 也需要按物理 microbatch 统计 prefill/decode 组成。

---

## 6. P3：Head Tile × Query Tile 二维复用微基准

`bench/reuse_tile_microbench.cpp`：合成 F16 KV，H=32/KH=8/G=4/D=128，32 线程，因果 mask，L=8192/16384，Q=1/16/64/128，Gtile∈{1,2,4}，Qtile∈{1,2,4,8}，每配置 warmup+2 reps，收集同一次执行 wall + 全线程 PMU（`results/p3/tile_reuse.jsonl`）。

L=16384，Q=128（共 2,105,408 个有效 query-KV pair）：

| Gtile | Qtile | ms | LLC miss/pair | ns/pair | IPC |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 391.32 | 52.43 | 185.9 | 1.49 |
| 1 | 4 | 177.75 | 3.11 | 84.4 | 3.27 |
| 2 | 4 | 226.05 | 2.65 | 107.4 | 2.42 |
| 4 | 1 | 165.31 | 8.09 | 78.5 | 1.97 |
| 4 | 2 | 220.77 | 2.19 | 104.9 | 2.28 |
| **4** | **4** | **152.78** | **1.68** | **72.6** | **2.34** |
| 4 | 8 | 179.26 | **1.00** | 85.1 | 2.40 |

其他点：L=8192,Q=128 最佳同样是 G4/Q2–Q4（75.8/76.0ms，LLC miss/pair 1.65/1.53）；Q=64,L=16k 最佳 G4/Q4（77.4ms，2.24 miss/pair）；Q=16 最佳 G4/Q1（19.98ms，8.68 miss/pair）。

判读：
- **Token 维复用确实显著降低 LLC miss/pair**：G4/Q1→G4/Q4 从 8.09 降到 1.68（4.8×），→G4/Q8 到 1.00；但 Qtile=8 时时间反而变慢（179 vs153ms），因为累加器/注册/栈压力（4 个 head × 8 个 token × 128 维 FP32）抵消了访存收益。Head Tile 与 Query Tile 之间存在明确资源权衡，支持 RQ2。
- 当前手写 2D fused 块即便在 Q=128 也只能比 Q_TILE=1 快 ~7.6%，与引擎里 Native tiled prefill 相对 U_F 的大幅优势相比仍不足；这解释了 U_SQ vs U_F 只有小幅提升（如 M128 1k：9.17 vs9.09 接近），而 U_S 直接调用 Native tiled 得到 11.91 vs21.05（4k）的大收益。后续应把 Native tiled 的分块方式与 Head 联合计算结合，而不是继续扩大简单 2D 手写块。
- 限制：Q=1 时 G4 只有 8 个任务（32 线程利用率 25%），Q=1 的时间不反映 split-KV 解码最佳实现，主要看 Q≥16；合成数据无真实模型分布，仅用于机制对照。

---

## 7. 按预先判据的研究决策

| 下一轮判据 | 本轮结果 | 决策 |
|---|---|---|
| 单 Forward Specialized 在几乎所有配置下最优 | 是：1k M≥32、4k M≤192 几乎全为 U_S/U_SP 最优；4k M256 S_S 略优（U_S decode 无 KV-split） | **重点研究阶段感知 Attention Kernel**；继续优化 U_S decode 并行 |
| 不同配置最优由固定 M 阈值区分 | 等长历史下是（U_S 几乎恒定最优，Oracle 与固定 U_S 差 <1%）；但 A–D 下相同 M 随 P/D 历史长度改变明显 | 暂停复杂动态预测器；研究“阶段/KV 工作集”感知执行；可先测简单规则是否足够 |
| 相同 M、不同 KV 长度下最优策略明显变化 | 是：B(P1k,D16k) 与 C(P16k,D1k) 在 M128 的 U_S/U_F 分别为 1.16 vs0.29 | 研究 KV 工作集感知执行策略（RQ1/RQ3） |
| Head Tile 与 Query Tile 存在稳定资源权衡 | 是：Q4 降 LLC miss 4.8×，Q8 继续降 miss 但时间回退 | 深入研究二维分块/缓存复用（RQ2），与现有 tiled GEMM 结合 |
| 动态 Oracle 相对调优后简单规则仍有 >15% 收益 | 否：等长历史固定 U_S 与 Oracle 差 <1%；A–D 存在较大差异但尚未证明复杂到必须动态预测 | 暂不开展预测式执行选择；先用历史长度+阶段规则验证 |
| Kernel 提速明显但 SLO Goodput 改善有限 | 是：chunked prefill cold TTFT -19%，但每请求仍有 ~10 次 >400ms 停顿、SLO400 0/6 | 研究执行与 Prefill 调度的联合优化（下一步接 SLOWeave/Sarathi） |

---

## 8. 下一步建议（按优先级）

1. **优化 U_S 内核**：decode 子阶段增加 KV 维拆分/任务粒度（当前 B=4 只有 24 任务，长 Decode 历史 B 场景下线程利用不足）；把模式传递从进程全局 hook 改为算子/task 级参数，支持同一次 forward 内 prefill/decode 使用不同内核且并发安全。
2. **测清 U_S/U_F 边界与物理 microbatch**：补 M=8/16/24/32 与 ub=128/256/512/2048 的组合；在 U_S 下同样按物理 ubatch 切分统计；PMU 直接测 U_S vs U_F 在 A/B/C/D 场景的 LLC miss、IPC、stall、attention wall。
3. **混合历史规则验证**：基于 P 长度、D 长度、M、线程数评估简单二维规则（如 `U_S if P_len >= threshold or M >= threshold else U_F`）相对逐配置 Oracle 的收益；只有简单规则不足时再考虑预测模型。
4. **真正调度/SLO 研究**：在修正后的 server 基准上实现多档 SLO（结合不同上下文纯 decode 基准），引入固定 chunk / AIMD / SLOWeave / Sarathi / 离线 Oracle 对照；以 ITL P95/P99、最大间隔、SLO 违反次数/请求、SLO 达标率与 Goodput 为主指标，不再单看 TPOT P50。
5. **2D 分块内核**：把 Native tiled 的 Q_TILE×KV_TILE GEMM 与 GQA head 联合计算融合，验证能否在 Q_TILE=4 下同时获得低 LLC miss 和高 IPC（微基准当前手写块受寄存器/栈压力限制）。
6. **跨模型与精度**：补 Qwen2.5-7B（G=7）等；按此前建议补长文本 PPL/检索任务/多轮生成；当前 logits 检查只能说明数值差异同量级，不能替代任务质量验证。

---

## 9. 本轮原始文件索引

- 补丁：`patches/llama_cpp_working_tree_full.diff`、`patches/README.md`
- P2 阶段感知执行：`bench/exec_strategy_runner.cpp`、`bench/run_p2_scan.sh`；结果 `results/p2/b4_L1k_meta.jsonl`、`results/p2/b4_L4k_meta.jsonl`、`results/p2/logits/`
- 混合历史 A–D：`bench/run_mixedhist.sh`；结果 `results/mixedhist/{A,B,C,D}_meta.jsonl`、`results/mixedhist/logits/`
- Microbatch：`bench/run_microbatch.sh`；结果 `results/microbatch/{ub2048,ub512,ub128}_meta.jsonl`
- Server 修正：`bench/server_mixed_bench.py`、`bench/run_server.sh`、`bench/analyze_server.py`；结果 `results/server/summary.md`、`bench_*.json`、`trace_*.jsonl`、`logs/server/*.log`
- P3 二维复用：`bench/reuse_tile_microbench.cpp`；结果 `results/p3/tile_reuse.jsonl`
- 代码改动位置：`ggml/src/ggml-cpu/ops.cpp`（`ggml_cpu_set_fa_specialized`、2D block、U_S/U_SP 分派、线程安全静态初始化）、`tools/server/server-context.cpp`（`[AGENTSTEP]` 日志）
