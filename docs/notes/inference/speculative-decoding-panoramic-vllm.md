---
title: "主流投机解码全景深度解析：范式演进、无损数学验证、Roofline 边界与 vLLM V1 源码实现"
date: 2026-12-27
summary: "从统一心智模型与 Roofline 硬件账出发，系统补全五大代际主流投机解码范式（N-gram/Suffix/Lookahead/LayerSkip、独立小模型、Medusa/Hydra、原生 MTP 与 EAGLE 1–4、DFlash 与 DSpark），完整推导无损概率拒绝采样与 FR-Spec 词表裁剪数学证明，并结合 vLLM V1 / ModelRunner V2 源码拆解执行闭环、Triton 验票内核与各类 Proposer 实现。"
tags:
  - "投机解码"
  - "MTP"
  - "EAGLE"
  - "DFlash"
  - "DSpark"
  - "vLLM"
  - "推理优化"
featured: false
order: 8
---

# 主流投机解码全景深度解析：范式演进、无损数学验证、Roofline 边界与 vLLM V1 源码实现

> **核心主线**：所有投机解码（Speculative Decoding）流派在 **Verify（Target 主模型单次前向并行验票）** 阶段高度一致；从早期小模型草拟演进到原生 MTP、EAGLE 1–4 再到 2026 年的 DFlash 与 DSpark，核心技术脉络始终围绕 **Draft（草稿阶段）** 在「主模型特征对齐度 × 词间条件依赖 × 并行度 × 高并发负载适配」四者之间的持续突破。

::: info 先厘清两个最常见的概念误区
- **原生 MTP 并非“多了 $K$ 层草稿层做并行预测”**：在 DeepSeek-V3、Qwen3、Qwen4 等原生 MTP 模型的生产部署中，通常只保留 **1 层轻量 MTP 模块**；所谓 `K=3` 或 `K=6`，是以**同一层权重串行自回归滚动 $K$ 步**，依次预测出 $K$ 个候选词，再打包交给主模型一次性并行验证。
- **原生 MTP 也并非“外挂独立小模型”**：MTP 模块在预训练阶段即与主干联合训练并内置于官方权重中，推理时直接复用主干的 `embed_tokens` 与 `lm_head`，并直接消费主干输出的连续隐状态（`hidden_states`）。
:::

---

## 一、统一心智模型与 Roofline 硬件账

大模型自回归 Decode（特别是低并发场景）受限于 **Memory-Bound（显存带宽瓶颈）**：每生成 1 个 token，数十层主干都必须把几十 GB 权重从显存完整搬运至片上一次，却只计算 `M=1` 的向量-矩阵乘（GEMV），Tensor Core 算力严重空转。如果一次性送入 `M = K + 1` 个 token，权重依然只需搬运 **1 遍**，验证延迟与 `M=1` 几乎持平。

### 1. 端到端加速判据与每步有效产出

所有投机解码均遵循 **Draft → Verify → Commit** 循环：轻量草稿器提出 $K$ 个候选 token $[d_0, d_1, \dots, d_{K-1}]$，拼接上一步刚确认的末位词 $t_{\text{last} }$ 构成长度为 $M = K + 1$ 的输入，交由目标模型一次并行验票。单步正式提交的合法 token 数恒为 $m = a + 1 \in [1, K+1]$（$a$ 为连续通过的草稿数，额外的 1 个来自首个失配位的纠错 token，或全通时白赚的 Bonus token）。

衡量系统是否真正提速，必须核算**单有效 token 的均摊时间成本**：

$$T_{\text{eff} } = \frac{T_{\text{draft} } + T_{\text{verify} } + T_{\text{overhead} } }{\mathbb{E}[a] + 1} < T_{\text{AR} }$$

其中 $T_{\text{AR} }$ 为普通自回归单步延迟。仅当 $T_{\text{eff} } < T_{\text{AR} }$ 时投机解码才带来净加速；若接受率偏低或草稿/调度成本过高，端到端吞吐反而会倒退。

### 2. 低并发 Memory-Bound 红利 vs 高并发 Compute-Bound 退化

投机解码的收益边界由硬件 Roofline 决定：

- **低并发（Memory-Bound 红利区）**：单并发下（如 RTX 4090 BF16 硬件拐点约 `163.7 FLOPs/Byte`），`BS=1, M=1` 深陷带宽受限斜坡区；将验证批量扩至 `M=4`（`K=3`）或 `M=7`（`K=6`）仍远低于拐点，Target 一次并行验票依托**权重复用**几乎不增加延迟，相当于用空闲算力换取有效吞吐。
- **高并发（Compute-Bound 退化区）**：当并发增至 `BS=64` 且仍对所有请求强行固定 `K=6` 时，单次验证的总 token 数飙升至 $M = 64 \times 7 = 448$。算术强度并非下降，而是**大幅飙升并越过硬件拐点冲入 Compute-Bound 平顶区**。此时多算 1 个 token 就实打实消耗 1 份算力——每个被拒绝的草稿 token 都沦为白烧的 **Wasted FLOPs**，叠加草稿自身延迟与额外 KV 读写，系统吞吐不升反降。这也是高并发场景必须动态收缩 $K$、或引入 **DSpark / EAGLE-Harness** 等负载自适应机制的根本原因。
- **串行 Draft 的 `lm_head` 带宽墙**：以 248,320 词表、隐藏维 2048 的 BF16 `lm_head`（权重约 `1.017 GB`）为例，单卡实测中 Target 一次计算 `M=4` 耗时 `1.080 ms`，而 MTP Draft 一次计算 `M=1` 耗时 `1.062 ms`（计算量缩减 4 倍耗时几乎无变化）。因此 MTP 串行滚 3 步需硬撞 3 次带宽墙（累计 `3.19 ms`）；而若改用一次并行吐出整块的草稿器（如 DFlash），将 $K$ 步合并为单次 `[K, H] × [H, V]`，权重仅搬运 **1 遍**，彻底绕开 `draft lm_head` 的线性带宽惩罚。

![M=K+1 错位并行验证、FR-Spec 无损残差恢复与 Roofline 硬件边界](/images/speculative-decoding-panoramic-vllm/verify-rejection-roofline.svg)

---

## 二、数学基石：无损验证、残差分布、Tree Attention 与三类“漂移”

### 1. 为什么 Verify 必须喂入 $M = K + 1$ 个 token？

自回归模型在每个输入位置预测的都是**下一个位置**的分布。当草稿给出 $K=3$ 个候选 $[d_0, d_1, d_2]$ 时，喂给 Target 的输入为 $[t_{\text{last} }, d_0, d_1, d_2]$（共 $M=4$ 个）。在 Causal Mask 作用下，一次前向输出 4 份精准错位对齐的分布：

- 位置 0（输入 $t_{\text{last} }$）产出 $p(\cdot \mid \text{prefix}, t_{\text{last} })$ → 验证 $d_0$；
- 位置 1（输入 $d_0$）产出 $p(\cdot \mid \text{prefix}, t_{\text{last} }, d_0)$ → 在假设 $d_0$ 成立的条件下验证 $d_1$；
- 位置 2（输入 $d_1$）产出 $p(\cdot \mid \dots, d_0, d_1)$ → 验证 $d_2$；
- 位置 3（输入 $d_2$）产出 $p(\cdot \mid \dots, d_0, d_1, d_2)$ → 仅当 $d_0, d_1, d_2$ 全部通过时采样 **Bonus token**。

由于位置 $i$ 的条件前缀假设 $0 \dots i-1$ 均已成立，验证必须从左向右严格截断至**首个拒绝位置 $j$**，并在位置 $j$ 写入主干纠错 token，右侧无效槽位统一填充 `-1`。

### 2. Greedy 验证与概率拒绝采样（含 FR-Spec 词表裁剪无损证明）

1. **贪心验证（`temperature = 0`）**：取 $\hat{y}_i = \arg\max_v \text{logits}_{\text{target} }[i, v]$，逐位比对 $d_i == \hat{y}_i$。遇到首个失配位 $j$ 写入 $\hat{y}_j$ 并中止；全部匹配则追加 $\hat{y}_K$。
2. **标准概率拒绝采样（`temperature > 0`，Leviathan et al. / Chen et al.）**：令同一前缀下经相同温度 / Top-k / Top-p 处理并归一化的 Target 与 Draft 分布分别为 $p(\cdot)$ 与 $q(\cdot)$。对候选 $x \sim q$，采样 $u \sim \mathcal{U}(0, 1)$：
   - **接受**：若 $u < \min\left(1, \frac{p(x)}{q(x)}\right)$，直接接受 $x$；
   - **拒绝与残差重采样**：首次拒绝时，必须从归一化正残差分布 $p_{\text{res} }(x) = \frac{\max(0, p(x) - q(x))}{\sum_z \max(0, p(z) - q(z))}$ 采样纠错词并中止验证。

**分布等价性证明**：令单步总接受概率 $\beta = \sum_y q(y)\min(1, p(y)/q(y)) = \sum_y \min(p(y), q(y))$，则正残差归一化分母恰好等于总拒绝概率 $\sum_z \max(0, p(z) - q(z)) = 1 - \beta$。任意词 $x$ 最终被输出的总概率为：

$$\Pr(\text{out} = x) = q(x)\min\left(1, \frac{p(x)}{q(x)}\right) + (1 - \beta) \cdot \frac{\max(0, p(x) - q(x))}{1 - \beta} = \min(p(x), q(x)) + \max(0, p(x) - q(x)) = p(x)$$

**关键推论：为何 FR-Spec 草稿词表裁剪（OOV 满足 $q(x)=0$）仍严格无损？**  
设 3 词词表的 Target 分布为 $p = [0.5, 0.3, 0.2]$，草稿将词 3 裁出短词表后分布为 $q = [0.6, 0.4, 0.0]$：
- 词 1 与词 2 的直接接受概率分别为 $0.6 \times (5/6) = 0.5$、$0.4 \times (3/4) = 0.3$，总拒绝概率为 $1 - 0.8 = 0.2$；
- 正残差 $\max(0, p - q) = [0, 0, 0.2]$，归一化得 $[0, 0, 1.0]$ —— 一旦拒绝，100% 补抽被裁掉的词 3；
- 最终输出分布为 $[0.5, 0.3, 0.2] \equiv p$，数学上分毫不差。若错误地在拒绝后直接按原分布 $p$ 重抽，词 1 的概率将被抬升至 $0.5 + 0.2 \times 0.5 = 0.6 \neq 0.5$，破坏无损保证。

### 3. 从链式验证到树状验证（Tree Attention）

单链草稿容错率低，首步猜错即全链作废。**SpecInfer、Medusa 与 EAGLE 系列**采用**草稿树（Draft Tree）**将多条共享前缀的候选分支扁平化为一维序列送入 Target，配套：
- **自定义 Tree Attention Mask**：每个节点仅能关注历史上下文及从根到自身的祖先链，屏蔽所有兄弟与无关分支；
- **对齐的 Tree Position IDs**：同一深度的节点共享相同的 RoPE 位置编码。

Target 单次前向后，验证器自根向下逐层验证并提交最长合法路径与叶节点 Bonus token，显著拉升单步期望产出。

### 4. 三类“非逐字一致”现象精准辨析

| 差异类型 | 触发机制 | 典型案例 | 是否真正有损 |
| :--- | :--- | :--- | :--- |
| **1. 算法级主动放宽** | 放弃严格分布等价，主干概率高于阈值或语义等价即放行草稿 | Medusa **Typical Acceptance**、Relaxed SD、Judge Decoding | **有损**（改写分布；代码、数学、严格 JSON 任务慎用） |
| **2. 实现级错误重抽** | 拒绝后直接从原分布 $p$ 重抽而非正残差 $\text{norm}(\max(0, p-q))$ | 自研验证器常见实现缺陷，过度放大草稿偏爱词概率 | **假无损**（概率分布偏移） |
| **3. 工程级浮点漂移** | 普通解码 `M=1` 与投机验证 `M=K+1` 走不同 GEMM 分块及累加顺序，BF16/FP8 不满足结合律 | Top-1/Top-2 logit 极接近时偶发单题分叉；全量 1,319 题 GSM8K 配对检验准确率持平 | **算法无损、工程非逐字一致**（需用统计检验而非逐字对比验收） |

---

## 三、主流投机解码五大范式演进全景

按演进主线——每一代方法精准攻克上一代的核心瓶颈——主流投机解码可归为五大范式：

![主流投机解码五大范式演进全景](/images/speculative-decoding-panoramic-vllm/spec-decode-taxonomy.svg)

### 1. 范式 1：免草稿模型 / 零训练检索与自投机（Draft-Model-Free）

此类方法不引入独立草稿权重，追求零显存增量或零训练成本：

- **N-gram / Prompt Lookup Decoding（PLD）**：在 CPU 侧用当前末尾 $n$-gram 扫描 Prompt 与已生成历史，命中后直接拷贝后续 $K$ 个 token 作为候选。零 GPU 算力、零显存开销，在 RAG 摘录、文档摘要与代码局部修改场景收益显著；在开放式生成中命中率极低。
- **Suffix Decoding（Arctic Inference 后缀树）**：相比 N-gram 仅查单请求固定窗口，维护**请求内 + 跨请求共享的动态后缀树（`SuffixDecodingCache`）**，按历史出现频次动态调节每条请求的变长投机长度，在多轮 Agent 工具调用与高频模板代码生成场景表现大幅超越普通 N-gram。
- **Lookahead Decoding（Jacobi 迭代）**：将自回归视作非线性不动点方程，利用 **Jacobi 迭代**维护二维窗口——**Lookahead 分支**并行推进生成 $n$-gram 池，**Verification 分支**同步验证匹配当前末词的候选。免训练、免外挂权重，但高并发下二维窗口额外算力成本偏高。
- **Self-Speculative / LayerSkip（层跳过与早退自投机）**：直接跳过主干部分中间层（或借助早退微调浅层子网）生成草稿，再由完整主干验证。完全复用权重与词表，但浅层直出的接受率通常低于专用特征级草稿头。

### 2. 范式 2：传统独立草稿小模型（Independent Draft-Model SD）

由 Leviathan et al.（ICML 2023）与 Chen et al.（DeepMind 2023）确立（如 `0.5B` 小模型草拟 + `32B` 大模型验证），随后 **SpecInfer（ASPLOS 2024）** 扩展至多小模型集成 + Tree Attention。

- **优势**：原理最直观，不侵入主模型架构。
- **局限**：小模型仅见离散 token 无法读取 Target 内部连续隐状态，接受率受限；要求 Tokenizer 严格一致（许多旗舰 MoE 模型并无匹配的轻量同族小模型）；且需额外维护完整权重与多层独立 KV Cache，部署偏重。

### 3. 范式 3：外挂多头草稿（Medusa 与 Hydra）

- **Medusa（ICML 2024）**：冻结主干，在顶层隐状态上并联 $K$ 个轻量 FFN/MLP 预测头（Head $k$ 专猜 $t+k$），一次前向并行吐出多位置分布并构造草稿树验证。草稿极快且无独立 KV Cache，但各头之间**零信息交互**——Head 2 预测时并不知道 Head 1 选了什么，导致靠后位置接受率快速下跌。
- **Hydra（NeurIPS 2024）**：将 Medusa 的独立头升级为**顺序依赖头（Sequentially Dependent Draft Heads）**，使第 $k$ 个头同时条件化于前 $1 \dots k-1$ 个已采样草稿的 token embedding，补齐词间依赖，成为迈向特征级自回归的过渡桥梁。

### 4. 范式 4：特征级串行自回归（原生 MTP 与 EAGLE 1–4 —— 当前生产主力）

第四代范式确立了当前生产最主流的骨架：**以极轻量（通常 1 层）Transformer 模块，同时吃进 Target 的连续隐状态与上一步刚确定的 token embedding，串行自回归滚动 $K$ 步**，彻底兼顾特征对齐与词间依赖。

![四大主流草稿范式内部数据流解剖：MTP、EAGLE-3/4、DFlash 与 DSpark](/images/speculative-decoding-panoramic-vllm/draft-paradigm-comparison.svg)

#### 原生 MTP（DeepSeek-V3 / Qwen3 / Qwen4）

- **原生一体、零额外蒸馏**：在预训练期即内置轻量 MTP 模块与主干联合训练，既能强化主干表征，又能在推理时直接复用官方权重及主干的 `embed_tokens` / `lm_head`，开箱即用。
- **串行滚步与系统瓶颈**：Step 0 用新确认的 $a+1$ 个 token 刷新 MTP 自身的单层 KV Cache，随后 Step $1 \dots K-1$ 以 `M=1` 串行滚步，每步都要完整搬运 1 遍 `draft lm_head` 权重，使草稿耗时随 $K$ 线性放大。
- **工程优化实证**：在 [Qwen4-35B-A3B-FP8 原生 MTP 单卡推理优化（vLLM PR #73269）](/projects/qwen4-mtp-vllm-sm89) 实践中，借助 **W4A16 NVFP4（Marlin）量化 + FR-Spec 短词表裁剪（248K → 128K）** 将 3 次 `draft lm_head` 耗时由 `3.19 ms` 压至 `0.50 ms`（**-84.3%**），配合 SM89 CuTe-DSL Skinny GEMM 调优，使长上下文代码对话安全扩展至 `K=6`，单步平均产出由 `3.7` 升至 `5.7 tokens`，吞吐从 `203.7` 提升至 `284.3 tok/s`（**+39.6%**）。
- **静态 $K$ 的跨域局限**：在低重复、高熵的中文技术问答场景下，接受率随 $K$ 增大快速衰减（`K=3` 约 `60.2%` 跌至 `K=6` 约 `38.9%`），硬设固定 `K=6` 反而导致端到端吞吐回落约 `4.5%`。

#### EAGLE 四代完整演进（EAGLE-1 → 2 → 3 → 4）

与出厂原装的 MTP 相对，**EAGLE** 面向任意冻结开源模型提供轻量外挂蒸馏方案，跨模型通用性极强：

1. **EAGLE-1（ICML 2024）**：发现在**特征层（倒数第二层 hidden states）**做自回归比离散 token 更平滑；引入**前移 1 步的采样 token embedding** 消除分支不确定性，并结合静态草稿树验证。
2. **EAGLE-2（EMNLP 2024）**：利用草稿置信度近似真实接受率，将静态树升级为**上下文感知动态草稿树（Dynamic Draft Tree）**——高置信分支深扩、低置信分支剪枝重排。
3. **EAGLE-3（NeurIPS 2025）**：移除前两代“硬回归顶层特征”对数据规模化的束缚，带来三项关键升级：① **融合主干低/中/高三层特征**（句法 + 语义 + 分布意图）；② 直接优化词表预测目标；③ 引入 **Training-Time Test（TTT）**，在训练期模拟自身多步递归输出，显著缩小训推分布偏移。
4. **EAGLE-4 & EAGLE-Harness（2026 前沿）**：在归一化单层三特征骨架中引入**滑动窗口注意力（Sliding-Window Attention）**抑制长上下文开销，配合低秩初筛 + 全头精排提速草稿；并推出硬件感知运行时 **EAGLE-Harness**——启动期实测当前 GPU 的 Draft / Verify 代价，低并发部署宽动态树、高并发自动切回紧凑动态链，避免大 Batch 吞吐退化。

### 5. 范式 5：块扩散与半自回归前沿（DFlash 与 DSpark）

为彻底打破第四代“串行滚动 $K$ 步”的草稿延迟墙与静态验证长度限制，2026 年的两类块级并行前沿范式给出了系统级解法：

- **DFlash（Block Diffusion for Flash Speculative Decoding）**：
  - **单次前向并行出整块**：采用轻量级多层块扩散草稿器，在输入块 `[t_last, [M], ..., [M]]`（块宽 $B = 8 \sim 16$）上启用**块内非因果双向注意力（Non-Causal Attention）**，1 次前向即可并行输出全块隐状态，并将 `draft lm_head` 合并为单次 `[B, H] × [H, V]`（权重仅搬运 1 遍）。
  - **Target 多层特征直注每层 KV Cache**：将 Target 提取的深层上下文特征投影后直接注入草稿器**每一层的 KV Cache**，防止语义信号跨层衰减。
  - **训练位置衰减与后缀衰减短板**：因验证遵循最长合法前缀截断，DFlash 训练期施加指数位置衰减权重 $w_k = \exp\left(-\frac{k-1}{\gamma}\right)$ 强化前缀精度；但推理端并行采样离散词仍缺乏严格顺序联动，块宽拉长后会显现 **Suffix Decay（后缀衰减）**。
- **DSpark（半自回归 + 置信度动态验证调度，2026）**：
  - **半自回归草稿（Parallel Backbone + 低秩 Markov Head）**：重计算由类似 DFlash 的并行主干 1 次完成，末端串接极轻量的**低秩串行 Markov Head**，自左向右将前一个采样词反馈给下一位置，以微小代价补足局部词间转移依赖，有效治愈 Suffix Decay。
  - **置信度动态验证调度（Confidence-Scheduled Verification）**：外挂轻量置信度头估计每个候选词的前缀存活概率，推理引擎依据单请求置信度曲线与实时系统并发负载，**按请求动态裁剪送入 Target 验证的候选长度**，显著外推高并发生产流量下的吞吐-延迟 Pareto 前沿。

### 6. 全流派横向对比与选型参考

| 方法 / 流派 | 草稿来源 | 生成方式 | 利用 Target 信息 | 核心优势 | 核心局限 / 适用边界 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **N-gram (PLD)** | 零模型（CPU） | KMP 查历史拷贝 | 无（离散 token） | 零显存、零训练；RAG/代码编辑极快 | 开放创作命中率极低；窗口固定 |
| **Suffix Decoding** | 零模型（CPU 树） | 跨请求后缀树变长 | 无（离散 token） | 零显存、按频次动态变长，Agent/模板强 | 依赖历史语料重复度 |
| **Lookahead** | 零模型（主干自算） | Jacobi 2D 窗并行 | 主干自身前向 | 免额外权重与训练、通用无损 | 窗口算力开销大，高并发易退化 |
| **LayerSkip** | 主干浅层早退 | 跳层串行草拟 | 共享前层隐状态 | 零额外权重、词表天然一致 | 常需早退微调，接受率低于专用草稿头 |
| **Draft-Model SD** | 同族独立小模型 | 串行 $K$ 步 | 无（离散 token） | 原理清晰、不改主模型结构 | 难找同词表小模型、显存重、接受率偏低 |
| **Medusa / Hydra** | 冻结主干+外挂头 | 并行 $K$ 头 / 顺序头 | 顶层 hidden state | Medusa 极快无 KV；Hydra 补词间依赖 | Medusa 靠后位盲猜掉点；需单独训头 |
| **原生 MTP** | **预训练原生自带** | 1 层串行滚 $K$ 步 | 顶层特征 + 共享 embed/lm_head | **零额外训练、开箱即用、对齐度极高** | 仅限原生模型；串行撞 $K$ 次 `lm_head` 带宽墙 |
| **EAGLE 1–3** | 冻结主干+蒸馏 1 层 | 串行 + 动态树 | 顶层（E3 融合低中高 3 层） | **跨模型通用性最强**，E3 接受率顶尖 | 需逐模型蒸馏；串行延迟随 $K$ 线性涨 |
| **EAGLE-4 / Harness** | 单层滑动窗草稿器 | 自适应树 ↔ 链 | 3 层归一化特征 | 启动实测硬件代价，高低并发通吃 | 需引擎集成运行时 Cost Model 与调度 |
| **DFlash** | 块扩散多层草稿器 | 1 次前向纯并行出块 | 多层特征直注每层 KV | **`lm_head` 仅搬 1 遍**，破串行延迟墙 | 长块尾部存在 Suffix Decay |
| **DSpark** | 并行主干+Markov 头 | 半自回归 + 动态裁长 | 深层特征 + 置信度头 | 兼顾速度与长块准度，高并发 Pareto 领先 | 引擎需支持逐请求变长验证与负载调度 |

::: tip 生产选型快速路径
1. **模型自带原生 MTP**（DeepSeek-V3 / Qwen3 / Qwen4）→ 优先原生 MTP，并通过 `draft_lm_head_quantization`（NVFP4 / FP8）与短词表裁剪压榨系统红利；
2. **通用开源模型且允许离线蒸馏** → 优先 **EAGLE-3**（高准度树验证）或 **DFlash**（1 步大块宽压草稿延迟）；
3. **零显存与零训练预算、高复现负载**（RAG / 代码编辑 / Agent 模板）→ 优先 **Suffix Decoding** 或 **N-gram**；
4. **高并发 Compute-Bound 线上服务** → 按 Roofline 拐点调小 $K$、关闭静态投机，或采用 **DSpark / EAGLE-Harness** 做负载自适应裁长。
:::

---

## 四、vLLM V1 投机解码源码级全景实现剖析

在推理引擎工程侧，vLLM V1 将各类投机解码算法收敛到统一的 **Proposer（草拟）— Target Verifier（并行验证）— RejectionSampler（Triton 无损验票）** 执行闭环，并在演进的 GPU ModelRunner V2 中进一步重构为统一的 `BaseSpeculator` 继承体系。

![vLLM V1 投机解码源码级执行闭环与架构地图](/images/speculative-decoding-panoramic-vllm/vllm-v1-spec-decode-pipeline.svg)

### 1. 源码目录地图：经典 V1 Proposer 与现代 V2 Speculator 对照

| 职责层次 | 真实源码路径 | 核心类与关键职责 |
| :--- | :--- | :--- |
| **配置分发层** | `vllm/config/speculative.py` | `SpeculativeConfig`：解析并校验 `method`（`ngram` / `suffix` / `draft_model` / `medusa` / `eagle` / `eagle3` / `mtp` / `dflash`）、`num_speculative_tokens`、`draft_lm_head_quantization` 等配置 |
| **调度与执行闭环** | `vllm/v1/core/sched/scheduler.py`<br/>`vllm/v1/worker/gpu_model_runner.py` | `Scheduler` 下发 `scheduled_spec_decode_tokens`；`GPUModelRunner.execute_model()` 编排 Target 并行前向、`RejectionSampler` 与 `propose_draft_token_ids()` |
| **无损验票（Triton）** | `vllm/v1/sample/rejection_sampler.py`<br/>`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py` | `RejectionSampler`：调度 `rejection_greedy_sample_kernel`、`rejection_random_sample_kernel` 与 `sample_recovered_tokens_kernel` |
| **免模型 Proposer** | `vllm/v1/spec_decode/ngram_proposer.py`<br/>`vllm/v1/spec_decode/suffix_decoding.py` | `NgramProposer`（Numba `@jit` KMP 匹配）；`SuffixDecodingProposer`（跨请求 `SuffixDecodingCache` 动态变长） |
| **多头 / 特征 AR / 块扩散** | `vllm/v1/spec_decode/{medusa,eagle,dflash}.py`<br/>`vllm/v1/worker/gpu/spec_decode/{speculator,eagle,mtp,dflash}/` | `MedusaProposer`；`EagleProposer` 与 V2 基类 `BaseSpeculator` → `DraftModelSpeculator` / `TargetDependentARSpeculator`（统一承载 `Eagle` 与 `MTP`）及 `DFlashSpeculator` |

### 2. 核心 1：`GPUModelRunner` 单步执行闭环与 KV Cache 零拷贝逻辑回滚

vLLM V1 取消了早期繁琐的物理 KV 块搬运回滚，把一轮投机解码压缩为兼容 **Full CUDA Graph** 的 4 步 GPU 流水线：

```python
# 简化自 vllm/v1/worker/gpu_model_runner.py :: execute_model() 核心闭环
# Step 1: 拼装 Flattened Batch（每请求包含 [t_last, d_0, ..., d_{K-1}]，共 M = K + 1 个 token）
model_output = self.model(
    input_ids=input_ids,                 # shape: [sum(K_i + 1)]
    positions=positions,                 # 树验证场景下同深度节点共享 RoPE 位置
    intermediate_tensors=intermediate_tensors,
)
# EAGLE-3 / DFlash 会同时提取 Target 多层 aux_hidden_states
hidden_states, aux_hidden_states = parse_target_outputs(model_output)
logits = self.model.compute_logits(hidden_states)

# Step 2: Triton RejectionSampler 批量无损验票（含贪心/随机混合 batch 与 Bonus token）
sampler_output = self.rejection_sampler(
    logits=logits,
    spec_decode_metadata=spec_decode_metadata,
    sampling_metadata=sampling_metadata,
    draft_probs=draft_probs,             # 贪心或免概率草稿器可传 None
)
# output_token_ids: [B, K + 1]，每行有效长度 num_accepted + 1，右侧无效槽位填 -1

# Step 3: KV Cache 零拷贝逻辑回滚
# Target 前向已将全部 K+1 个 token 写入 Paged KV Cache；
# 验证后仅需把各请求逻辑长度 num_computed_tokens 推进 (num_accepted + 1)。
# 被拒草稿占据的物理 KV 槽位无需显存拷贝或清零，下轮按新 slot_mapping 自动覆写！

# Step 4: 生成下一轮草稿，回传 Scheduler 拼入下一步
draft_token_ids = self.propose_draft_token_ids(
    scheduler_output=scheduler_output,
    sampled_token_ids=valid_sampled_token_ids,
    hidden_states=hidden_states,
    aux_hidden_states=aux_hidden_states,
)
```

### 3. 核心 2：`RejectionSampler` 与 Triton 无损验票内核

在 `vllm/v1/sample/rejection_sampler.py` 中，每个 Triton Program 负责一条请求从 `0..K` 的完整扫描，避免 Python 循环与 Host-Device 同步：

- **`rejection_greedy_sample_kernel`**：沿累计偏移 `cu_num_draft_tokens` 顺序比对 `draft_token_ids[i] == target_argmax[i]`，遇到首个失配即写入 Target 纠错词并跳出；全通则写入 `bonus_token_ids[req_idx]`，其余槽位保持 `-1`。
- **`rejection_random_sample_kernel` + `sample_recovered_tokens_kernel`**：先由 `sample_recovered_tokens_kernel` 在词表维完成 $\text{norm}(\max(0, p - q))$ 的残差采样得到 `recovered_token_ids`（需对全零/NaN 做好边界保护，避免 `tl.argmax` 越界落到 `vocab_size` 引发 OOV 异常），再由 `rejection_random_sample_kernel` 逐位执行 $u < p(x)/q(x)$ 判定并取回对应纠错词。

```python
# --- vLLM V1 内部 Triton Kernel 启动接口（vllm/v1/sample/rejection_sampler.py）---
# rejection_random_sample_kernel[(batch_size,)](
#     output_token_ids,       # [B, max_spec_len + 1], 初始填充 -1
#     cu_num_draft_tokens,    # [B], flattened 序列中每请求的草稿偏移
#     draft_token_ids,        # [total_draft_tokens]
#     draft_probs,            # [total_draft_tokens, V] 或 None (NO_DRAFT_PROBS)
#     target_probs,           # [total_draft_tokens, V]
#     bonus_token_ids,        # [B, 1]
#     recovered_token_ids,    # [total_draft_tokens], 由 sample_recovered_tokens_kernel 预采样
#     uniform_probs,          # [total_draft_tokens]
#     is_greedy,              # [B], 支持同一 batch 内混跑贪心与概率请求
#     max_spec_len, vocab_size,
#     NO_DRAFT_PROBS=(draft_probs is None),
# )

# --- 等价 PyTorch 参考实现（清晰展示除零保护与 FR-Spec OOV 无损恢复）---
def probabilistic_rejection_sample(
    draft_tokens: torch.Tensor,   # [B, K]
    draft_probs: torch.Tensor,    # [B, K, V]（被裁 OOV 位置严格为 0.0）
    target_probs: torch.Tensor,   # [B, K + 1, V]
) -> tuple[torch.Tensor, torch.Tensor]:
    B, K = draft_tokens.shape
    out = torch.full((B, K + 1), -1, dtype=torch.int64, device=draft_tokens.device)
    num_accepted = torch.zeros(B, dtype=torch.int64, device=draft_tokens.device)
    u = torch.rand((B, K), device=draft_tokens.device)

    for b in range(B):
        accepted_all = True
        for i in range(K):
            x = int(draft_tokens[b, i].item())
            p_x = target_probs[b, i, x]
            q_x = draft_probs[b, i, x]
            if q_x == 0:
                accept_prob = 1.0 if p_x > 0 else 0.0
            else:
                accept_prob = min(1.0, float((p_x / q_x).item()))

            if float(u[b, i].item()) < accept_prob:
                out[b, i] = x
                num_accepted[b] += 1
            else:
                res = torch.clamp(target_probs[b, i] - draft_probs[b, i], min=0.0)
                res_sum = res.sum()
                dist = (res / res_sum) if res_sum > 0 else target_probs[b, i]
                out[b, i] = torch.multinomial(dist, num_samples=1).item()
                accepted_all = False
                break
        if accepted_all:
            out[b, K] = torch.multinomial(target_probs[b, K], num_samples=1).item()
    return out, num_accepted
```

### 4. 核心 3：`EagleProposer` / `TargetDependentARSpeculator` 如何统一承载 EAGLE 与 MTP？

原生 MTP 与 EAGLE-1/2/3 在推理期的执行骨架高度同源——在经典 V1 中统一由 `vllm/v1/spec_decode/eagle.py`（`EagleProposer`）驱动，在 ModelRunner V2 中则抽象为 `vllm/v1/worker/gpu/spec_decode/` 下的 `TargetDependentARSpeculator`（供 `MTPSpeculator` 与 `EagleSpeculator` 继承复用）：

1. **Step 0 刷新 KV vs Step $1 \dots K-1$ 串行滚步**：Step 0 需喂入本轮新确认的 $a+1$ 个 token 及其 Target `hidden_states` 来刷齐草稿单层 KV Cache，随后只取末位隐状态过 `draft lm_head` 产出 $d_0$；Step $1 \dots K-1$ 严格以每请求 `M=1` 串行推进。
2. **EAGLE-3 特征融合与动态树**：`method="eagle3"` 在入口融合 Target 三层特征；树验证模式调用 `propose_tree()` 维护 `tree_draft_pos_offsets` 与树掩码。
3. **`share_target_lm_head` 在线量化与 CUDA Graph 零同步词表映射**：在 `vllm/v1/worker/gpu/spec_decode/eagle/utils.py` 中，`share_target_lm_head()` 支持直接共享 Target `lm_head` 或调用 `quantized_lm_head_copy()` 构造 `fp8` / `nvfp4` 副本；若叠加 FR-Spec 短词表裁剪，需在 `load_model()` 阶段将短词表映射表 `_draft_shortlist_ids` 固化到静态 GPU 地址上，采样期于 CUDA Graph 内直接执行 `torch.index_select`（贪心）或静态 `_draft_scatter_buf.index_copy_`（概率），**全程零 Host-Device 同步**。

```python
# EagleProposer / TargetDependentARSpeculator 核心草拟循环（含 CUDA Graph 静态词表重映射）
draft_token_ids = []

# Step 0: 用本轮新确认 token 与 Target hidden_states 刷齐 Draft 单层 KV Cache
hidden_states = self.draft_model(
    input_ids=shifted_target_token_ids,          # 已右移对齐的新确认 token
    positions=target_positions,
    hidden_states=target_hidden_states,          # EAGLE-3 为 3 层融合特征，MTP 为顶层特征
)
last_hidden = hidden_states[last_token_indices]  # 仅取每请求末位 -> shape [B, H]

for step in range(self.num_speculative_tokens):
    logits = self.compute_draft_logits(last_hidden, spec_step_idx=step)
    if self.use_draft_logits:
        # 概率采样需在完整 Target 词表空间进行：写入静态 -inf 缓冲区，零动态分配
        if self._draft_shortlist_ids is not None:
            buf = self._draft_scatter_buf[: logits.shape[0]]
            buf.index_copy_(1, self._draft_shortlist_ids, logits.to(buf.dtype))
            logits = buf
        next_draft = gumbel_sample(logits, ...)
    else:
        next_draft = greedy_argmax(logits)
        # 贪心模式：CUDA Graph 捕获图内直接用静态映射表重映射回 Target ID
        if self._draft_shortlist_ids is not None:
            next_draft = torch.index_select(self._draft_shortlist_ids, 0, next_draft)

    draft_token_ids.append(next_draft)

    if step + 1 < self.num_speculative_tokens:
        # Step 1..K-1：严格以每请求 M=1 串行前进一步，更新 Draft KV Cache
        last_hidden = self.draft_model(
            input_ids=next_draft,
            positions=next_positions,
            hidden_states=last_hidden,
        )
```

### 5. 核心 4：免模型（N-gram / Suffix）与并行块草稿（Medusa / DFlash）实现对照

```python
# === A. NgramProposer (vllm/v1/spec_decode/ngram_proposer.py)：纯 CPU Numba KMP ===
@jit(nopython=True)
def _find_subarray_kmp(context: np.ndarray, n: int, k: int) -> np.ndarray:
    # 取 context 末尾长度 n 的后缀为 pattern，用 KMP LPS 数组在历史中 O(L) 定位首次匹配
    # __init__ 阶段会主动以 np.zeros(1024, dtype=np.int32) 预热 Numba JIT 消除首请求编译抖动
    # 命中 idx 后直接返回 context[idx + n : idx + n + k]
    ...

# === B. SuffixDecodingProposer (vllm/v1/spec_decode/suffix_decoding.py)：跨请求后缀树 ===
for i, sampled_ids in enumerate(sampled_token_ids):
    if not sampled_ids or input_batch.num_tokens_no_spec[i] >= self.max_model_len:
        draft_token_ids.append([])
        continue
    # 查询请求内 + 跨请求 SuffixDecodingCache，按历史频次返回动态变长候选链
    result = self._suffix_cache.speculate(req_id, context_ids, max_spec_tokens=...)
    draft_token_ids.append(result.token_ids)

# === C. MedusaProposer (vllm/v1/spec_decode/medusa.py)：顶层特征并行多 FFN 头 ===
# 零 Draft KV Cache：一次前向由 K 个独立 MLP 头同时产出 K 份 logits
medusa_logits = self.model(target_hidden_states)

# === D. DFlashSpeculator (vllm/v1/worker/gpu/spec_decode/dflash/)：块扩散单次并行 ===
# 1) 将 Target 多层特征投影写入 DFlash 草稿器每一层的 Context KV Cache
# 2) 拼装查询块 [t_last, MASK, ..., MASK] (块宽 B)，以 Non-Causal Attention 单次前向算完全块隐状态
# 3) 单次 batched lm_head: [B, H] @ [H, V] -> 并行输出 B-1 个候选（权重仅从显存搬 1 遍）
```

### 6. vLLM V1 生产启动配置速查（`--speculative-config`）

```bash
# 1. 原生 MTP（DeepSeek-V3 / Qwen3 / Qwen4 等，推荐启用 draft_lm_head_quantization）
vllm serve <target-model> \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3, "draft_lm_head_quantization": "nvfp4"}'

# 2. EAGLE-3（外挂三层特征融合单层草稿头）
vllm serve <target-model> \
  --speculative-config '{"method": "eagle3", "model": "<eagle3-draft-repo>", "num_speculative_tokens": 5}'

# 3. DFlash（块扩散单次前向出整块，如块宽 16 对应 15 个草稿词）
vllm serve <target-model> \
  --speculative-config '{"method": "dflash", "model": "<dflash-draft-repo>", "num_speculative_tokens": 15}'

# 4. 传统独立小模型（需与主干共享 Tokenizer）
vllm serve <target-model> \
  --speculative-config '{"method": "draft_model", "model": "<small-draft-model>", "num_speculative_tokens": 5}'

# 5. 免模型检索：N-gram (PLD) 与 Suffix Decoding（零额外显存）
vllm serve <target-model> \
  --speculative-config '{"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4, "prompt_lookup_min": 2}'

vllm serve <target-model> \
  --speculative-config '{"method": "suffix", "num_speculative_tokens": 8}'
```

---

## 五、关键工程边界与架构取舍复盘

1. **为什么同样草拟 6 个词，DFlash 在 `draft lm_head` 这一步不会像原生 MTP 那样撞 6 次显存带宽墙？**  
   算法与硬件两层因素叠加：算法上 DFlash 靠块内非因果双向注意力 1 次前向算齐 6 个位置的隐状态；更核心的硬件账在于 **Roofline 权重复用**——MTP 串行 6 步必须做 6 次 `[1, H] × [H, V]`，把上 GB 的 `lm_head` 权重从显存实打实搬运 6 遍；DFlash 将 6 行合并为 **1 次** `[6, H] × [H, V]`，权重仅搬运 1 遍，在 Memory-Bound 区间算 6 行与算 1 行耗时近乎相等。
2. **高并发下静态投机解码会撞上 Compute-Bound 天花板，线上应如何治理？**  
   线上流量通常存在波峰波谷，且编程助手、交互式 Agent 等场景对单用户 ITL/TPOT 极为敏感。工程实践应围绕硬件 Roofline 拐点做动态调控：低并发启用长步数或动态树压低 ITL；并发上升逼近 Compute-Bound 时自动调小 $K$、退回普通解码，或接入 **DSpark / EAGLE-Harness** 实现逐请求按置信度与负载动态裁长。
3. **已有原生 MTP 的模型，应先优化系统算子还是直接切换 EAGLE-3 / DFlash？**  
   先以 Torch Profiler 量化接受率与算子占比：若原生 MTP 接受率本身已经很高（如代码长上下文 `K=3` 近 90%），核心矛盾在草稿与主干的访存/算子效率，优先做 `draft lm_head` 量化、词表裁剪与窄矩阵乘调优的投入产出比最高（零训练成本）；若原生 MTP 接受率偏低或步数拉长后受制于串行草稿延迟上限，再进一步评估 **EAGLE-3**（提准度）或 **DFlash / DSpark**（破串行延迟墙与高并发瓶颈）。
4. **为什么在 vLLM V1 中实现 FR-Spec 短词表裁剪必须使用静态 GPU 缓冲区重映射？**  
   vLLM V1 Decode 强依赖 **Full CUDA Graph** 消除 CPU 调度与算子发射气泡。若在草稿采样后回传 CPU 查表或动态分配显存张量，将直接触发 Host-Device 同步并破坏图回放。将 `_draft_shortlist_ids` 与 `_draft_scatter_buf` 在 `load_model()` 阶段固定于静态 GPU 地址，贪心走 `torch.index_select`、随机走 `index_copy_`，才能在保证图捕获完整性的同时维持 Target 全词表无损验证。

---

## 延伸阅读

- [LLM 推理核心机制：Continuous Batching、PagedAttention、RadixAttention 与投机解码](/notes/inference/batching-paged-radix-speculative)
- [Qwen4-35B-A3B-FP8 原生 MTP 投机解码单卡推理优化（vLLM PR #73269）](/projects/qwen4-mtp-vllm-sm89)
- [NVIDIA GPU 架构演进、Tensor Core 矩阵乘指令与 FlashAttention 协同优化全景](/notes/inference/gpu-arch-gemm-flashattention)
