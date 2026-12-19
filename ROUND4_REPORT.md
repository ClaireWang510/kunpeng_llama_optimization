# 第四轮：补齐 Decode 并行与跨模型泛化（逻辑链收尾）

> 承接 `ROUND3_REPORT.md`。本轮针对剩余两个最直接的逻辑缺口：
> （1）U_S 的 Decode 子阶段补 KV-split 并检验 B 场景差距是否主要来自并行不足；
> （2）U_S 从 GQA ratio=4 推广到任意 GQA ratio（重点验证 Qwen2.5-7B G=7）。
> 完整 diff 已更新至 `patches/llama_cpp_working_tree_full.diff`。

## 1. U_S Decode 子阶段 KV-split

### 实现
在 `ggml_compute_forward_flash_attn_ext_f16_decode_specialized` 的 mode 3/4 中：
- Decode token 任务从 `Dcnt × n_kh` 扩展为 `Dcnt × n_kh × Sdec`；
- `Sdec = clamp(nth / Dcnt, 1, 16)`（受 workspace 与线程数约束），使 32 线程下每个 decode token 的 KV 区间拆成多块并行处理；
- 复用 `params->wdata` 中的 partial 缓冲（`[decode_token][q_head][chunk][M,S,V]`），K/V block 计算后 barrier + online-softmax 归并；
- 同时用 `ggml_fa_make_groups(rk, 4, ...)` 将 Head 组拆成 4/2/1 子组，使 mode 3/4 支持 GQA ratio 1–8（不再限定 4）；`multi_fused_ok` 对 mode 3/4 放开到 rk≤8，避免 G=7 模型回退 Native。

### 4B 验证（Qwen3-4B Q4_0）
- **C 场景（P=16K, D=1K, M=128, 32 线程, reps=2）**：U_F `78.9–83.4 ms/tok`，U_S `26.07/26.34 ms/tok`（约快 3.0×），与拆分前（约 26.3 ms/tok）一致，logits Top-1 100%、maxabs 0.156。
- **B 场景（P=1K, D=16K, M=128, 32 线程, reps=2）**：U_F `12.42 ms/tok`，U_S `13.94/13.95 ms/tok`，U_S 仍比 U_F 慢约 12%；拆分 KV 后并未消除 B 场景差距。
- **结论（重要负结果）**：B 场景的差距**不能只归因于 Decode 子阶段任务数不足**。拆分后任务数从 24 增加到 240，但 U_S 仍慢约 12%；剩余成本可能来自：
  1. U_S 的 prefill 与 decode 两阶段之间的额外 barrier；
  2. partial 写入/归并的额外内存流量；
  3. 在 unified `kv_rows` 长列表下，tiled prefill 与 fused decode 的 mask 扫描/缓存行为差异（B 场景总 `kv_rows` 约 50K，但每个 token 有效历史不等）。
  下一步需在 U_S 内用 per-phase profiler/PMU 分别计时 prefill tiled、decode fused、barrier、reduce 四段，定位 12% 来源；当前不能把 B 差距简单表述为“仅并行不足”。

### Server 复核
新解码路径在修正后的 server 上 smoke（reps=1，budget128，`GGML_FA_SPECIALIZED=us`）：cold TTFT `6044 ms`、warm ITL max `858.8 ms`、>400ms/请求仍为 31（3 请求合计），运行正常；与前一轮 U_S server 结果一致。

## 2. E7：GQA ratio=7（Qwen2.5-7B）初步跨模型验证

模型：`qwen2.5-7b-instruct-q4_k_m`（H=28, KH=4, G=7, 28 层）；B=4，L=512，32 线程，reps=2，`results/e7/qwen25_7b_L512_meta.jsonl`。

| M | 策略 | ms/tok（中位） | Fused paths | 相对 U_N |
|---:|---|---:|---|---:|
| 64 | U_N | 19.32 | [0,0,0] | 1.00× |
| 64 | U_S | **16.35** | [0,0,28] | **1.18×** |
| 128 | U_N | 16.53 | [0,0,0] | 1.00× |
| 128 | U_S | **15.04** | [0,0,28] | **1.10×** |

- 28 层全部命中 specialized 路径 `[0,0,28]`；G=7 按 4+2+1 子组联合计算正常，说明阶段感知内核已跨出 G=4 限定。
- 数值：4 条序列保存点中 Top-1 3/4 一致（75%），maxabs `0.566`，差异大于 4B 的 0.2 量级；可能是 G=7 的 3 个分组/分块累加顺序差异与 7B logits 尺度共同导致，需补 PPL/更广 logits 分布确认，当前不能宣称 7B 质量等价。
- 限制：本轮仅在 L=512 短上下文验证功能/初步加速，尚未做 7B 长上下文（8K/16K）与 PMU；需在下一轮补 L=4K/16K 与 Qwen2.5-1.5B（G=6）长上下文验证。

## 3. 当前完整逻辑链状态

| 逻辑环节 | 当前证据 | 状态 |
|---|---|---|
| 现象：Native 长上下文 P^2 级退化、Fused 稳定 | E2/PMU 多深度、多线程、LLC miss 与时间线性 R²≈0.9997 | 强 |
| 机制：Head 维复用降低 LLC miss | 2×2 归因、A–D PMU、C/D miss 少 8–11×、Attention 快 3–3.9× | 强 |
| 机制：Token 维 Prefill 复用 | 2×2 归因 Prefill 收益 1.3–2.0×；A–D C/D attention 3.7×；P3 微基准 miss/pair 降 4.8× | 较强（缺指令/栈溢出直接计数） |
| 阶段感知单 Forward 收益 | U_S 1k/4k/8k/混合历史全面优于 S_S 与 U_F；server cold TTFT -11%、ITL p95 -8% | 强 |
| 不同历史/形状下策略变化 | A–D 同 M 下 U_S/U_F 从 0.29× 到 1.16×；U_S 等长矩阵接近 Oracle（<1%） | 已证明；简单规则尚需验证 |
| Decode 并行不足解释 B 场景 | 已加 KV-split，任务 24→240，但 U_S 仍慢 12% | **未闭合**：需按阶段拆解 12% 来源 |
| 跨模型 G=6/7 | G=7 L=512 初步命中并快 10–18% | 初步；缺长上下文与精度 |
| 服务级 SLO 改善 | U_S/阈值删除改善 TTFT/ITL 长尾，但 SLO400 仍 0/6 | 明确为调度层后续问题 |
| 硬件机制严格区分容量/带宽/预取 | LLC miss 线性、线程均衡 CV 小；缺 uncore DDRC 直接计数 | 待 E9 |

## 4. 本轮文件
- 补丁：`patches/llama_cpp_working_tree_full.diff`
- 新验证结果：`results/round4_smoke/{B2,C2}_meta.jsonl`、`results/e7/qwen25_7b_L512_meta.jsonl`、`results/server_us2/`
- 日志：`logs/round4_smoke_*.log`、`logs/e7_qwen25_7b_L512.log`、`logs/server_us2/`
