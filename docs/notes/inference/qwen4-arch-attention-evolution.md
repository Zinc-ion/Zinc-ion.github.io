---
title: "从 Qwen4 现代架构出发：主流 Attention 演进、GDN/MLA 与长上下文组件全景"
date: 2026-12-28
summary: "以 Qwen4-35B-A3B-FP8 混合架构为解剖样本，系统拆解 30L GDN + 10L QSA、细粒度 MoE、HyperConnection、PLE/Engram CPU Offload 与原生 MTP 五大组件，并沿 MHA → MQA → GQA → MLA → 线性注意力/GDN → Hybrid Attention 主线完成内存复杂度、数学推导与工程权衡全景对比。"
tags:
  - "Qwen4"
  - "Attention"
  - "GQA"
  - "MLA"
  - "GDN"
  - "Hybrid Attention"
  - "MoE"
  - "Engram"
featured: false
order: 9
---

# 从 Qwen4 现代架构出发：主流 Attention 演进、GDN/MLA 与长上下文组件全景

> **核心主线**：现代长上下文大模型在推理侧面临的根本矛盾，是 **KV Cache 显存容量** 与 **Decode 访存带宽** 的双重挤压。本文以单张 48 GB RTX 4090 上实测跑通 256K 上下文的 **Qwen4-35B-A3B-FP8** 现代混合架构为解剖样本，先拆解其五大标志性组件如何协同打破单卡显存与带宽上限，再沿 **MHA → MQA → GQA → MLA → 线性注意力 / GDN → Hybrid Attention** 的完整技术谱系，给出严格的数学推导、硬件执行形态与工程选型账本。

::: info 先厘清两个最常见的概念误区
- **GDN（Gated DeltaNet）并非“某种压缩率更高的 KV Cache”，而是无 KV Cache 的固定状态矩阵**：它不会按序列长度追加历史 Key / Value 列表，而是将历史信息持续增量覆写进一张固定尺寸的二维关联记忆矩阵 $S_t$ 中。因此在 `1K` 与 `256K` 上下文下，GDN 层的显存占用与单步 Decode 计算量完全恒定（$O(1)$）。
- **PLE / Engram 并非“像 RAG 一样查表后跳过主干前向计算”**：它确实将海量静态实体、专有名词、固定搭配与局部 N-gram 知识剥离到外挂条件查表中，但推理时并不会绕开主干网络直接吐答案；而是每步按当前 token ID 从主机锁页内存异步拷入极小的特征向量，经门控机制融合进主干隐藏状态，随后继续走完完整的 40 层前向——本质是用廉价的主机内存白换静态记忆容量，释放稀缺的 GPU 显存与主干推理参数。
:::

---

## 一、Qwen4-35B-A3B 现代混合架构全景拆解

传统的稠密 Transformer 架构（全层 GQA + 稠密 FFN + 单路残差）在迈向百 K 乃至百万级上下文时，会同时遭遇参数显存膨胀、KV Cache 线性爆显存、长距离 Decode 带宽打满以及深层表征退化四重瓶颈。**Qwen4-35B-A3B-FP8**（总参约 35B，每 token 仅激活约 3B 参数）集中体现了新一代长上下文高效架构的五大设计范式：

![Qwen4-35B-A3B-FP8 现代混合架构全景与数据流拆解](/images/qwen4-arch-attention-evolution/qwen4-arch-overview.svg)

| 架构组件 | 结构规格 | 精度与存放位置 | 核心工程价值 |
| :--- | :--- | :--- | :--- |
| **① 3:1 混合注意力** | 40 层 = **30 层 GDN** + **10 层 QSA**（10 组 `3+1` 堆叠） | GDN 固定状态；QSA 配合 **FP8 KV Cache** | 3/4 层零 KV 增长、1/4 层保全局精确召回；49K 上下文全网 40 层注意力仅占 `0.70 ms/step`（`4.7%`） |
| **② 细粒度稀疏 MoE** | **256 路由专家 top-8** + **1 共享专家** | Router 与共享专家 **BF16**；路由专家 **Block-wise `[128,128]` FP8** | 大幅拉开总参/激活比；共享专家放独立辅助 CUDA Stream，实测 **98.6%** 耗时被路由 MoE 掩盖 |
| **③ HyperConnection (HC)** | 多路并行残差流替代单路 `x + f(x)` | 轻量 `hc_up` / `hc_down` 投影保持 **BF16** | 动态混合多路残差特征、缓解深层表征坍缩；窄维度投影需靠 Skinny GEMM 消除小矩阵启动与回退开销 |
| **④ PLE / Engram** | 词元 / 局部 N-gram 条件记忆大表 | 启用 `cpu_offload` 驻留**主机锁页内存**，按步异步拷入 GPU 门控融合 | 将静态知识剥离出主干与显存，省下数十 GB VRAM；单步拷贝融合仅占 **`4.6 µs`（`0.03%`）** |
| **⑤ 原生 1 层 MTP** | 1L QSA + MoE 轻量化草稿模块 | 与主干共享 `embed_tokens` 与 `lm_head` | 联合预训练对齐度高；单层串行滚动 $K$ 步交 Target 并行验 $M=K+1$，释放低并发 Decode 吞吐红利 |

### 1. 40 层 3:1 混合注意力（30L GDN + 10L QSA）

主干 40 层并未采用单一注意力算子，而是按 **`3 层 GDN + 1 层 QSA`** 的周期重复 10 组：

- **30 层 GDN（Gated DeltaNet，占 3/4）**：每层仅维护一个固定维度的二维递归状态矩阵 $S_t$（加极短的局部卷积状态），不存历史 KV Cache。无论上下文拉长到 49K 还是 256K，这 30 层的显存占用与单步 Decode 延迟始终纹丝不动；
- **10 层 QSA（全注意力，占 1/4）**：保留完整的 token-to-token 全局查阅能力，配合推理期 `--kv-cache-dtype fp8` 将单 token KV 字节再砍一半。每经过 3 层高效状态整合，紧接 1 层无损全局扫描，将远距离的精确事实、变量名或代码片段直接拉回当前隐藏流。

### 2. 细粒度 MoE（256 路由 top-8 + 1 共享专家）与混合精度双流并行

相比早期 8 专家 top-2 的粗粒度 MoE，将专家切细为 **256 个路由专家（每 token 激活 8 个）+ 1 个常驻共享专家** 能在同等激活 FLOPs 下提供更高的组合专业化程度。在推理系统中，不同子模块遵循严格的**精度—并行度分工**：

- **Router（`mlp.gate`）保留 BF16**：门控路由打分直接决定专家拓扑选择，微小数值扰动即可导致 top-8 路由跳变，且计算量极小，因此必须保高精度；
- **256 路由专家采用 Block-wise `[128, 128]` FP8**：与 DeepSeek-V3 同源，权重离线按 `128 × 128` 二维块存储 FP32 缩放因子，激活在线沿 $K$ 维每 `1 × 128` 动态计算放缩因子，有效隔离单通道离群值，并在主计算流中由 `fused_moe_kernel` 吃满原生 FP8 Tensor Core；
- **1 共享专家（`shared_expert`）保留 BF16 并在辅助流并行**：所有 token 共享的通用变换保留 BF16，推理引擎将其派发至独立辅助 CUDA Stream，与主计算流的路由 MoE 并发执行。在单卡正式 Trace 中，共享专家及其激活算子有 **`98.6%`** 的时间被路由 MoE 完整掩盖，几乎不额外增加端到端延迟——这也是做算子融合优化时必须核对流重叠、避免对“已被掩盖的辅助流”做无效融合的典型案例。

### 3. HyperConnection（HC）多路残差流与窄矩阵乘特征

经典 Pre-Norm Transformer 的残差连接 $x_{l+1} = x_l + f_l(x_l)$ 只有一条固定宽度的主干高速路，层数加深时容易出现浅层特征被冲刷或深层特征同质化（Representation Collapse）。**HyperConnection** 将单路残差扩展为 $n$ 路并行的隐藏残差流，在进入 Attention / MoE 子层前由轻量投影与动态系数聚合出子层输入（`hc_down`），计算完成后再按动态权重分配写回多条残差流（`hc_up`），在不改变子层隐藏维的前提下显著增强跨层信息路由能力。

从底层推理视角看，HyperConnection 的 `hc_up` / `hc_down` 以及 Router 等投影属于典型的**未量化 BF16 窄矩阵乘（Skinny GEMM）**——单并发解码时输入行数为极小的 $M \in \{1, 4, 7\}$。若推理引擎缺乏针对目标 GPU（如 SM89 RTX 4090）的专用 Skinny GEMM 调优配置，内核会回退至通用 cuBLAS / 旧架构 WMMA 实现，导致 SM 占用不足与大量无谓 Split-K 读写。补齐 SM89 CuTe-DSL Skinny GEMM 调优表（已合入 vLLM PR #73269）即可无损将这类投影的带宽利用率拉近物理上限。

### 4. PLE / Engram：词元条件记忆表与 CPU Offload

语言模型参数实际上同时承担着两类截然不同的职责：**动态组合推理**与**静态知识查表**（如世界地名、专有名词、历史年份、常见库函数签名与固定搭配）。让深层注意力与 MoE 权重反复编码这些静态映射既浪费算力又侵占显存。

**PLE / Engram** 将海量静态词元 / 局部 N-gram 关联特征抽离为一张超大条件记忆表。在单卡 48 GB 显存下，仅 35B 主干权重就已占据约 `36.5–38.2 GiB`，不可能再将数十 GB 的外挂查表留在显存内。因此部署时启用 `--engram-config '{"cpu_offload":true}'` 将大表常驻在 **主机 CPU 锁页内存（Pinned Memory）** 中：每解码一步仅依据当前极少数 token ID 查出对应行，经 PCIe 异步 DMA 拷入 GPU，再通过门控与主干隐藏状态融合。因为每步搬运字节极小，在单卡 RTX 4090 真实 Trace 中，整步 Engram 拷贝加融合合计仅耗时 **`4.6 µs/step`（占比 `0.03%`）**——用几乎可忽略的延迟，以廉价主机内存换来了数十 GB 的静态记忆容量。

### 5. 原生 1 层 MTP（Multi-Token Prediction）

模型末尾原生内置了 **1 层轻量化 MTP 模块**（1L QSA + MoE），在预训练阶段即与 40 层主干联合优化，并直接共享主干的 `embed_tokens` 与 `lm_head`（248K 词表）。解码阶段以这一层轻量权重自回归串行滚动 $K$ 步（如 `K=3` 或 `K=6`）生成候选草稿，再拼接最新确认词构成 $M = K + 1$ 批量送入 40 层主干一次性并行验证，将单并发带宽受限转化为多 token 权重复用红利。关于 MTP 数学无损验证、Roofline 边界与 `draft lm_head` 量化/裁剪的完整剖析，详见 [主流投机解码全景深度解析](/notes/inference/speculative-decoding-panoramic-vllm)。

---

## 二、经典 Softmax Attention 演进：MHA → MQA → GQA 与稀疏/局部变体

要理解为何现代架构会先后走向 MLA、GDN 乃至 3:1 Hybrid，必须先算清标准 Softmax Attention 的显存与带宽账。

### 1. KV Cache 显存与 Decode 带宽的定量推导

对于包含 $L_{\text{attn} }$ 层全注意力的自回归模型，在批量大小 $B$、KV 头数 $n_{\text{kv} }$、单头维度 $d_h$、上下文长度 $S$ 以及单元素字节数 `bytes`（BF16/FP16 为 `2`，FP8 为 `1`）下，KV Cache 总显存占用为：

$$\text{KV Bytes} = 2 \cdot B \cdot L_{\text{attn} } \cdot n_{\text{kv} } \cdot d_h \cdot S \cdot \text{bytes}$$

其中系数 `2` 分别对应历史 Key 与 Value 两个张量。在自回归 Decode 阶段，每生成 1 个新 token 都必须把这整份 $\text{KV Bytes}$ 从显存（HBM / GDDR）完整扫描进片上计算单元一遍。

以一个典型中大型配置为例：$L_{\text{attn} } = 64$、Query 头数 $n_q = 64$、$d_h = 128$、BF16（`2 Bytes`），在单请求（$B=1$）、$S = 128\text{K}$ 上下文下：

| 机制 | $n_{\text{kv} }$ 配置 | 相对压缩比 | 单请求 128K KV 显存（BF16） | 核心特点与工程边界 |
| :--- | :---: | :---: | :---: | :--- |
| **MHA** | $n_{\text{kv} } = n_q = 64$ | `1×` | **`256 GiB`** | 每个 Q 头独占完整 K/V；1 TB/s 显存带宽下仅单步读 KV 就要 `~275 ms`，完全不可用 |
| **MQA** | $n_{\text{kv} } = 1$ | **`64×`** | **`4 GiB`** | 全部 Q 头共享 1 份 K/V，Decode 算术强度提升 $n_q$ 倍；但表达力退化明显，且多卡 `TP > 1` 无法切分 KV 头只能各卡冗余拷贝 |
| **GQA** | $n_{\text{kv} } = 8$（组大小 $G=8$） | **`8×`** | **`32 GiB`** | 每 $G = n_q / n_{\text{kv} }$ 个 Q 头共享 1 组 K/V；质量几乎持平 MHA，且 KV 头数天然对齐 `TP=2/4/8` 无冗余切分 |

GQA 成为 Llama-3、Qwen2.5 等一代开源模型标配的核心原因，在于它同时带来了**三重收益**：KV 显存容量压缩 $G$ 倍、Decode 注意力访存带宽压缩 $G$ 倍，以及同组 $G$ 个 Query 头共享同一块 KV 带来的片上算术强度提升（$G$ 倍复用）。但从上表也能直观看到：**即便压缩了 8 倍，单个 128K 请求仍需 `32 GiB` KV 显存**；当并发请求数 $B$ 或上下文长度 $S$ 继续放大，线性增长项 $O(S)$ 依然会迅速击穿显存天花板。

### 2. 局部窗口（SWA）与稀疏注意力（Sparse / NSA）的边界

在保持 Softmax 框架不变的前提下，社区还沿着“减少参与计算的 token 数量”探索了两条路线：

1. **Sliding Window Attention（SWA，如 Mistral / Gemma）**：强制每层只保留最近 $W$ 个 token（如 $W = 4096$）的 KV Cache，超出窗口即驱逐。单层 KV 存储由 $O(S)$ 降为常数 $O(W)$，依靠多层堆叠获得理论感受野 $L \cdot W$。但其本质仍是**局部硬截断**——跨越窗口边界的精确信息必须经过多层隐状态接力传递，无法保证超长文档中单点细节（如 50K 之前定义的常量或 JSON 键值）的无损精确检索。
2. **块稀疏与原生稀疏注意力（Block-Sparse / NSA 等）**：将历史序列按块做粗粒度压缩汇总，解码时先做全局块打分，再仅加载 Top-$k$ 相关细粒度 KV 块与局部滑窗参与精确注意力计算。这能把单步 Decode 的**有效读取带宽与算力**从 $O(S)$ 压到 $O(k \cdot B_{\text{blk} } + W)$，大幅加速长序列读取；然而为了支持任意查询随时命中历史任意块，全量历史 KV 仍须驻留在显存（或分级 Offload 缓存）中，**显存容量复杂度本质上仍是线性 $O(S)$**。

---

## 三、低秩压缩路线：MLA（Multi-Head Latent Attention）核心数学与矩阵吸收

GQA 压缩 KV 的方式是粗粒度的“删减头数”。DeepSeek-V2 / V3 提出的 **MLA（Multi-Head Latent Attention）** 则提出了一条更精细的数学路径：**保留完整的多头表达能力，但将所有头的 Key 和 Value 联合投影压缩进同一个极窄的低秩潜在向量（Latent Vector）中存储**。

### 1. 联合低秩压缩：为什么推理期绝不能显式还原存盘？

设当前第 $t$ 步输入隐藏状态为 $h_t \in \mathbb{R}^d$。MLA 先通过降维投影矩阵 $W^{DKV} \in \mathbb{R}^{d_c \times d}$（其中潜在维度 $d_c \ll n_h d_h$，例如 DeepSeek-V3 中 $d_c = 512$，而完整多头维度 $n_h d_h = 128 \times 128 = 16384$）生成紧凑的联合潜在向量 $c_t^{KV}$，再通过上投影还原各头的无位置内容部分：

$$c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{d_c}, \qquad k_t^C = W^{UK} c_t^{KV}, \qquad v_t^C = W^{UV} c_t^{KV}$$

同理，Query 侧也常做低秩压缩 $c_t^Q = W^{DQ} h_t,\; q_t^C = W^{UQ} c_t^Q$ 以降低训练期激活显存。

**关键工程前提**：如果在推理期把展开后的 $k_t^C, v_t^C$ 存进 KV Cache，显存占用就会瞬间退化成庞大的全量 MHA（甚至比 GQA 大出数倍），压缩前功尽弃。MLA 省显存的唯一方式，是**KV Cache 里只存压缩后的极窄向量 $c_t^{KV}$**。但这就带来一个直接问题：Decode 时每来一个新 Query，如果把历史上万个 $c_j^{KV}$ 临时全乘上 $W^{UK}, W^{UV}$ 还原回高维，计算量和临时显存都会爆炸——破解这一矛盾的钥匙正是 **矩阵吸收（Weight Absorption）**。

### 2. 矩阵吸收（Weight Absorption）核心推导

先看第 $t$ 步的 Query 内容向量与第 $j$ 步历史 Key 内容向量的注意力点积（为简洁起见写出单头形式，各头独立并行）：

$$(q_t^C)^T k_j^C = \left(W^{UQ} c_t^Q\right)^T \left(W^{UK} c_j^{KV}\right) = (c_t^Q)^T \underbrace{\left(W^{UQ\,T} W^{UK}\right)}_{\text{静态吸收矩阵 } W_{\text{abs} }^K} c_j^{KV}$$

由于 $W^{UQ}$ 与 $W^{UK}$ 在推理期都是固定权重，利用矩阵乘法结合律，可以直接将 $W^{UK}$ **吸收进 Query 投影侧**（等价地，在生成单步 $q_t^C$ 后立即左乘 $(W^{UK})^T$——行向量视角下等价于右乘 $W^{UK}$——得到投影至潜在空间的查询 $\tilde{q}_t = (W^{UK})^T q_t^C \in \mathbb{R}^{d_c}$）。如此一来，注意力分数只需拿 $\tilde{q}_t$ 直接与缓存中的低秩向量 $c_j^{KV}$ 做点积，**全程不需要还原任何历史 Key**！

同样的结合律也适用于 Value 侧的加权求和与输出投影 $W^O$：

$$o_t = W^O \sum_{j=1}^{t} p_{t,j}\, v_j^C = W^O \sum_{j=1}^{t} p_{t,j} \left(W^{UV} c_j^{KV}\right) = \underbrace{\left(W^O W^{UV}\right)}_{\text{吸收进输出投影} } \left(\sum_{j=1}^{t} p_{t,j}\, c_j^{KV}\right)$$

在 Decode 阶段，只需用注意力权重 $p_{t,j}$ 直接在 $d_c$ 维潜在空间对 $c_j^{KV}$ 加权求和，得到 1 个汇总向量后再统一乘回 $W^{UV}$ 与 $W^O$，**历史 Value 同样全程无需显式展开**。

### 3. 为什么必须引入 Decoupled RoPE（解耦旋转位置编码）？

标准 Transformer 依赖 RoPE（Rotary Position Embedding）注入相对位置信息。若直接对展开后的 $q_t^C$ 和 $k_j^C$ 施加位置相关的正交旋转矩阵 $R_t, R_j$，注意力点积会变成：

$$\left(R_t W^{UQ} c_t^Q\right)^T \left(R_j W^{UK} c_j^{KV}\right) = (c_t^Q)^T W^{UQ\,T} \underbrace{R_t^T R_j}_{R_{j-t} } W^{UK} c_j^{KV}$$

**致命冲突在于**：与历史位置 $j$ 相关的旋转矩阵 $R_{j-t}$ 硬生生卡在了 $W^{UQ\,T}$ 与 $W^{UK}$ 中间！每个历史 token $j$ 的 $R_{j-t}$ 各不相同，矩阵乘法**无法越过 $R_{j-t}$ 把两个静态权重预乘吸收**，一旦直接套用 RoPE，MLA 的矩阵吸收就彻底失效。

DeepSeek 给出的优雅解法是 **Decoupled RoPE（解耦位置编码）**——将每个头的维度一分为二：

- **NoPE 内容支路**：完全不加 RoPE，走共享低秩潜在向量 $c_t^{KV} \in \mathbb{R}^{d_c}$，完美支持矩阵吸收；
- **独立 RoPE 位置支路**：额外开辟极小维度 $d_r$（如 $d_r = 64$），生成带位置编码的查询 $q_t^R = \text{RoPE}(W^{QR} c_t^Q)$ 与**所有头共享的单个位置键** $k_t^R = \text{RoPE}(W^{KR} h_t) \in \mathbb{R}^{d_r}$（类似 MQA 仅存 1 份）。

两路点积相加即得最终注意力打分：

$$s_{t,j} = \frac{\tilde{q}_t^T c_j^{KV} + (q_t^R)^T k_j^R}{\sqrt{d_h + d_r} }$$

最终每层每 token 仅需缓存 **$(c_t^{KV},\; k_t^R)$** 共 $d_c + d_r$ 个元素（如 `512 + 64 = 576` 维），显存开销仅相当于 `2.25` 个 128 维标准 KV 头，却保住了 128 个注意力头的表达能力。

::: tip 推理引擎双路径分化：Prefill 展开 vs Decode 吸收
在 vLLM / SGLang / FlashMLA 等引擎实现中，MLA 通常区分两种执行路径：
- **Decode 阶段（Memory-Bound）**：坚决走**矩阵吸收路径**。因为全部 $n_h$ 个 Query 头共享读取同一份 $(c_j^{KV}, k_j^R)$，数学形态等价于一个头维 `576`、组大小高达 `128` 的超宽 MQA，算术强度飙升数十倍，能以极低带宽开销跑满 Tensor Core；
- **Prefill 阶段（Compute-Bound）**：吸收路径会在更高的 `512` 维上算 $QK^T$ 与 $PV$，反增算力开销；因此在长输入 Prefill 时往往直接按分块显式展开为标准 $K, V$ 喂给 FlashAttention，只将紧凑的 $(c_t^{KV}, k_t^R)$ 落盘至 KV Cache。
:::

**MLA 的本质边界**：尽管 MLA 把每 token 的 KV 存储斜率压到了极致，但每个历史 token 依然要写入一条 $(c_t^{KV}, k_t^R)$，**显存容量与长序列 Decode 读取量本质上仍按 $O(S)$ 线性增长**。要想彻底抹平随长度增长的显存与算力曲线，就必须跳出 Softmax KV Cache 框架，进入线性状态模型路线。

### 4. 可运行参考实现：MLA 矩阵吸收与 Decoupled RoPE 等价性校验（PyTorch）

下面给出单步 Decode 场景下「显式还原 $K^C, V^C$」与「矩阵吸收直接消费低秩缓存 $(c^{KV}, k^R)$」的对照实现，两者数值严格等价（FP32 误差在 `1e-6` 量级内）：

```python
import math
import torch
import torch.nn.functional as F

def mla_decode_naive_vs_absorbed(
    q_c: torch.Tensor,         # [H, d_h]        当前步 NoPE 查询
    q_r: torch.Tensor,         # [H, d_r]        当前步已施加 RoPE 的查询
    c_kv_cache: torch.Tensor,  # [S, d_c]        低秩 KV 潜在缓存（无须存 K/V！）
    k_r_cache: torch.Tensor,   # [S, d_r]        全头共享的解耦 RoPE Key 缓存
    W_uk: torch.Tensor,        # [H, d_h, d_c]   Key 上投影权重
    W_uv: torch.Tensor,        # [H, d_v, d_c]   Value 上投影权重
    W_o: torch.Tensor,         # [H, d_model, d_v] 输出投影（按头切片）
):
    H, d_h = q_c.shape
    d_r = q_r.shape[-1]
    scale = 1.0 / math.sqrt(d_h + d_r)

    # 路径 A：朴素显式还原 K^C、V^C（推理期会造成显存与带宽回退，仅作数学真值对照）
    K_c = torch.einsum("hdc,sc->hsd", W_uk, c_kv_cache)           # [H, S, d_h]
    V_c = torch.einsum("hvc,sc->hsv", W_uv, c_kv_cache)           # [H, S, d_v]
    scores_a = (
        torch.einsum("hd,hsd->hs", q_c, K_c)
        + torch.einsum("hr,sr->hs", q_r, k_r_cache)
    ) * scale
    probs_a = F.softmax(scores_a, dim=-1)                         # [H, S]
    o_heads_a = torch.einsum("hs,hsv->hv", probs_a, V_c)          # [H, d_v]
    out_naive = torch.einsum("hmv,hv->m", W_o, o_heads_a)         # [d_model]

    # 路径 B：矩阵吸收（Decode 热路径：绝不展开历史 K^C 与 V^C）
    q_tilde = torch.einsum("hdc,hd->hc", W_uk, q_c)               # W^{UK} 吸收进 Query 侧 -> [H, d_c]
    scores_b = (
        torch.einsum("hc,sc->hs", q_tilde, c_kv_cache)
        + torch.einsum("hr,sr->hs", q_r, k_r_cache)
    ) * scale
    probs_b = F.softmax(scores_b, dim=-1)                         # [H, S]
    o_latent = torch.einsum("hs,sc->hc", probs_b, c_kv_cache)     # 直接在 d_c 维潜在空间加权汇总
    W_o_abs = torch.einsum("hmv,hvc->hmc", W_o, W_uv)             # W^{UV} 可离线预乘吸收进 W^O
    out_absorbed = torch.einsum("hmc,hc->m", W_o_abs, o_latent)   # [d_model]

    return out_naive, out_absorbed

if __name__ == "__main__":
    torch.manual_seed(7)
    S, H, d_h, d_v, d_c, d_r, d_model = 256, 8, 64, 64, 128, 32, 512
    out_a, out_b = mla_decode_naive_vs_absorbed(
        torch.randn(H, d_h), torch.randn(H, d_r),
        torch.randn(S, d_c), torch.randn(S, d_r),
        torch.randn(H, d_h, d_c) * 0.1, torch.randn(H, d_v, d_c) * 0.1,
        torch.randn(H, d_model, d_v) * 0.1,
    )
    print("max_abs_diff:", (out_a - out_b).abs().max().item())    # 典型 < 1e-6
```

---

## 四、常数显存路线：从线性注意力到 GDN（Gated DeltaNet）

### 1. 核函数线性注意力与“只增不忘”的记忆冲突

标准 Softmax 注意力之所以必须保留全部历史 KV，是因为 $\exp(q_t^T k_j)$ 的非线性耦合阻止了将求和提前归约。早期线性注意力（Linear Attention）用正特征映射 $\phi(q_t)^T \phi(k_j)$ 近似指数核，借助结合律把 $(QK^T)V$ 改写为 $Q(K^T V)$，从而写成递推状态形式（略去归一化项与特征映射记号）：

$$S_t = S_{t-1} + v_t k_t^T \in \mathbb{R}^{d_v \times d_k}, \qquad o_t = S_t q_t$$

这套递推将每步显存与计算一举压到常数 $O(1)$，但在真实语言建模与长上下文任务中表现很差，根源在于 **“只增不忘”导致的记忆覆盖冲突（Additive Interference）**：
- 一个 $d_v \times d_k$ 的矩阵最多只能无冲突地存储 $d_k$ 组两两正交的键值映射；
- 只要上下文长度 $S > d_k$（例如 $d_k=128$ 而 $S=32\text{K}$），不断叠加 $v_t k_t^T$ 会让旧记忆与新记忆在有限子空间里反复混叠、范数膨胀，最终查出的 $S_t q_t$ 退化为一团模糊均值。

### 2. 门控遗忘（Retention / GLA / Mamba-2）：引入衰减门 $\alpha_t$

为了阻止记忆无限堆积，RetNet、GLA（Gated Linear Attention）与 Mamba-2 引入了指数衰减门控 $\alpha_t \in (0, 1)$（由固定标量演进为输入依赖的数据门控）：

$$S_t = \alpha_t S_{t-1} + v_t k_t^T$$

门控遗忘让模型能够平滑淡忘陈旧语境、在话题切换时快速清零旧状态，显著拉近了与 Transformer 的困惑度差距。但它仍存在一个结构性短板：**标量门控 $\alpha_t$ 只能对整个状态矩阵“一刀切”衰减，无法实现精准的键值覆写**。举例而言，当长代码上下文里变量 `timeout` 从 `10` 被改写为 `30`，而其他几十个变量保持不变时，纯衰减门要么把所有历史记忆一起冲淡，要么让 `10` 与 `30` 叠加冲突。

### 3. Delta Rule 与 Gated DeltaNet（GDN）：可精准擦写的关联记忆矩阵

**DeltaNet** 与 **Gated DeltaNet（GDN）** 把状态矩阵 $S_{t-1} \in \mathbb{R}^{d_v \times d_k}$ 直接视作一张**快速权重关联记忆表（Fast-Weight Associative Memory）**，其查询映射为 $k \mapsto S_{t-1} k$。当新的键值 $(k_t, v_t)$（经 $L_2$ 归一化使 $\|k_t\|_2 = 1$）到达时，不再盲目做加法，而是对在线重建误差 $\mathcal{L}_t(S) = \frac{1}{2}\|S k_t - v_t\|_2^2$ 执行一步带输入自适应步长 $\beta_t \in (0, 1)$ 的梯度下降（即经典的 **Delta Rule**）：

1. **先读旧记忆**：用当前键 $k_t$ 查询现有状态，得到记忆中已存的旧值 $\hat{v}_t = S_{t-1} k_t$；
2. **只写残差误差**：仅针对新值与旧记忆的差值 $(v_t - S_{t-1} k_t)$ 做定向增量修正：

$$S_t = S_{t-1} + \beta_t \left(v_t - S_{t-1} k_t\right) k_t^T = S_{t-1}\left(I - \beta_t k_t k_t^T\right) + \beta_t v_t k_t^T$$

观察右侧的算子 $(I - \beta_t k_t k_t^T)$ 可以看出其几何精妙之处：它是一个**广义 Householder 投影矩阵**。对于与 $k_t$ 方向一致的旧条目，它按比例 $\beta_t$ 精准擦除并覆写为新值 $\beta_t v_t$；而对于与 $k_t$ 正交的其他无关历史记忆 $k_{\perp}$（满足 $k_t^T k_{\perp} = 0$），满足 $(I - \beta_t k_t k_t^T) k_{\perp} = k_{\perp}$，**完全不受干扰**！

**Gated DeltaNet（GDN）** 进一步把 **全局自适应衰减 $\alpha_t \in (0, 1)$**（负责宏观话题切换时的快速清场）与 **Delta Rule 精准擦写** 融为一体，得到完整的状态更新与输出方程：

$$S_t = \alpha_t S_{t-1}\left(I - \beta_t k_t k_t^T\right) + \beta_t v_t k_t^T, \qquad o_t = S_t q_t$$

### 4. Prefill 与 Decode 的双重硬件形态：分块 WY 并行 vs $O(1)$ 原地更新

GDN 之所以能大规模落地到 Qwen4 这类现代主力架构中，关键在于它在推理的两个阶段切换出了两种截然不同的硬件执行形态：

- **Prefill 阶段（Chunkwise Parallel + WY 表示，吃满 Tensor Core）**：若在 32K–256K 长输入上按 $t=1\dots S$ 逐步串行更新 $S_t$，GPU 会完全退化为标量流水线、算力空转。GDN 将序列切分为长度 $C$（如 $C=64$）的块，利用数值线性代数中的 **WY 表示（Householder 乘积压缩）**，将块内 $C$ 个秩-1 投影 $\prod_{i=1}^C (I - \beta_i k_i k_i^T)$ 改写为紧凑的块级低秩形式 $I - W_c U_c^T$（通过求解极小的 $C \times C$ 下三角方程得到块系数）。由此 Prefill 被拆解为**块内高并行矩阵乘（打满 Tensor Core）+ 块间轻量状态递推**，总算力保持 $O(S)$ 线性，吞吐比肩 FlashAttention-2（社区通常基于 FLA / Triton 分块内核实现）。
- **Decode 阶段（单步 $O(1)$ 状态原地更新）**：每吐出 1 个新 token，只需读取本层固定大小的二维状态矩阵 $S_{t-1}$（典型大小仅数百 KB 至数 MB，且完全不随上下文增长），原地完成一次轻量向量-矩阵读写并输出 $o_t = S_t q_t$。无论历史对话是 `1K` 还是 `256K`，这 30 层的显存占用与单步访存时间完全恒定。

### 5. 固定状态矩阵的物理上限

尽管 GDN 在关联记忆覆写上大幅超越了传统线性注意力，但它仍受制于**信息论容量天花板**：固定维度 $H \cdot d_k \cdot d_v$ 的状态矩阵不可能无损压缩数十万 token 中的任意离散细节。在需要逐字精确召回的任务上——例如长文大海捞针（NIAH）、跨 40K 上下文准确复述某个唯一 UUID / 函数变量名、或高密度键值检索——纯线性状态架构终究会出现压缩失真与召回衰减。这正是现代大模型没有走向“100% 纯线性”，而是不约而同收敛到 **Hybrid Attention** 的根本原因。

### 6. 可运行参考实现：GDN 逐步递归 Decode vs 分块 WY 并行 Prefill（PyTorch）

为直观展示 GDN 在 **Decode（单步 $O(1)$ 原地更新）** 与 **Prefill（Chunkwise WY 块级矩阵乘并行）** 两种硬件形态上的严格数学等价性，下面给出完整的 PyTorch 参考实现。关键在于令累积衰减 $\gamma_i = \prod_{m=0}^{i} \alpha_m$，并定义块内单位下三角矩阵 $M_{i,j} = \beta_i \frac{\gamma_i}{\gamma_j} (k_i^T k_j)$（$j < i$，$M_{i,i}=1$），借助 `solve_triangular` 即可一次性并行解出整个分块的等效写回矩阵 $U$：

```python
import torch
import torch.nn.functional as F

def gdn_recurrent_decode(
    Q: torch.Tensor,      # [T, d_k]
    K: torch.Tensor,      # [T, d_k] (已 L2 归一化)
    V: torch.Tensor,      # [T, d_v]
    alpha: torch.Tensor,  # [T] in (0, 1)，全局衰减门
    beta: torch.Tensor,   # [T] in (0, 1)，Delta 覆写步长
    S_init: torch.Tensor, # [d_v, d_k] 初始固定状态矩阵
):
    """Decode 执行形态：逐步原地更新固定尺寸状态 S_t，显存与单步算力恒定 O(1)"""
    S = S_init.clone()
    outs = []
    for t in range(Q.shape[0]):
        a, b = alpha[t], beta[t]
        k, v, q = K[t], V[t], Q[t]
        # 1. 先读出当前键 k 对应的旧记忆 S @ k，仅对衰减后残差 (v - a * (S @ k)) 做秩-1 定向覆写
        old_val = S @ k                                           # [d_v]
        S = a * (S - b * torch.outer(old_val, k)) + b * torch.outer(v, k)
        # 2. 用新状态直接查出输出 o_t = S_t @ q_t
        outs.append(S @ q)
    return torch.stack(outs, dim=0), S

def gdn_chunkwise_wy_prefill(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
    alpha: torch.Tensor, beta: torch.Tensor, S_init: torch.Tensor,
    chunk_size: int = 64,
):
    """Prefill 执行形态：分块 WY 表示，块内全走 Tensor Core GEMM，块间仅传递状态 S"""
    T, d_k = Q.shape
    d_v = V.shape[-1]
    S = S_init.clone()
    outs = []

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        C = end - start
        Qc, Kc, Vc = Q[start:end], K[start:end], V[start:end]
        ac, bc = alpha[start:end], beta[start:end]

        # 块内累积衰减 gamma_i = prod_{m=0..i} alpha_m（对数域累加防下溢）
        log_g = torch.cumsum(torch.log(ac), dim=0)                # [C]
        gamma = torch.exp(log_g)                                  # [C]
        decay_mat = torch.exp(log_g[:, None] - log_g[None, :])    # [C, C], gamma_i / gamma_j

        # 构造单位下三角矩阵 M：M[i, j] = beta_i * (gamma_i / gamma_j) * (k_i^T k_j) (j < i)
        strict_lower = torch.tril(torch.ones(C, C, device=Q.device, dtype=Q.dtype), diagonal=-1)
        M = torch.eye(C, device=Q.device, dtype=Q.dtype) + (
            (bc[:, None] * decay_mat * (Kc @ Kc.T)) * strict_lower
        )

        # WY 核心：一次性求解极小的 C×C 下三角线性系统，解耦块内并行与块间状态
        W_mat = torch.linalg.solve_triangular(M, (bc * gamma)[:, None] * Kc, upper=False, unitriangular=True)
        U_tilde = torch.linalg.solve_triangular(M, bc[:, None] * Vc, upper=False, unitriangular=True)
        U = U_tilde - W_mat @ S.T                                 # [C, d_v]

        # 块内并行输出（跨块历史衰减项 + 块内因果 GEMM 项）
        causal_mask = torch.tril(torch.ones(C, C, device=Q.device, dtype=Q.dtype))
        A_intra = (Qc @ Kc.T) * decay_mat * causal_mask           # [C, C]
        O_chunk = (gamma[:, None] * (Qc @ S.T)) + (A_intra @ U)   # [C, d_v]
        outs.append(O_chunk)

        # 块间状态递推：将整块对 S 的净影响合并为单次 GEMM 写回
        tail_decay = torch.exp(log_g[-1] - log_g)                 # gamma_{C-1} / gamma_i
        S = gamma[-1] * S + U.T @ (tail_decay[:, None] * Kc)

    return torch.cat(outs, dim=0), S

if __name__ == "__main__":
    torch.manual_seed(42)
    T, d_k, d_v = 128, 32, 32
    Q = torch.randn(T, d_k)
    K = F.normalize(torch.randn(T, d_k), dim=-1)                  # L2 归一化保 Householder 稳定性
    V = torch.randn(T, d_v)
    alpha = torch.empty(T).uniform_(0.85, 0.99)
    beta = torch.empty(T).uniform_(0.05, 0.80)
    S0 = torch.randn(d_v, d_k) * 0.1

    o_rec, s_rec = gdn_recurrent_decode(Q, K, V, alpha, beta, S0)
    o_wy, s_wy = gdn_chunkwise_wy_prefill(Q, K, V, alpha, beta, S0, chunk_size=32)
    print("output diff:", (o_rec - o_wy).abs().max().item())      # 典型 < 1e-5
    print("state  diff:", (s_rec - s_wy).abs().max().item())      # 典型 < 1e-5
```

---

## 五、为什么走向 Hybrid Attention？工程实测账本与架构选型矩阵

将前面四节的演进主线收束到同一坐标系下，可以清晰看到主流 Attention 架构如何在「**显存容量 × Decode 带宽 × 超长精确召回**」这一不可能三角中迭代逼近帕累托前沿：

![主流 Attention 架构演进与 KV / 状态存储机制全景对比](/images/qwen4-arch-attention-evolution/attention-kv-evolution.svg)

### 1. 六类主流 Attention 架构全维对比矩阵

| 架构机制 | 历史缓存对象 | 单请求显存复杂度 | Decode 单步访存特征 | 超长精确召回 | 典型代表模型 | 推理引擎与后端需求 |
| :--- | :--- | :---: | :--- | :---: | :--- | :--- |
| **MHA** | 全头完整历史 $K, V$ | $O(S)$（最大斜率 `1×`） | 极重 Memory-Bound，算术强度最低 | 极强 | GPT-3 / 早期 Llama | FlashAttention-2/3 + Split-KV (FlashDecoding) |
| **GQA** | 分组共享历史 $K, V$ | $O(S)$（压缩 $n_q / n_{\text{kv} }$×） | 带宽降 $G$×，组内 $G$ 个 Q 复用 KV | 强 | Llama-3 / Qwen2.5 / Qwen3 | FlashAttention-2/3 / FlashInfer + PagedAttention |
| **SWA** | 仅近 $W$ 步窗口内 $K, V$ | $O(W)$（单层常数） | 恒定 $O(W)$，极轻 | 弱（跨窗依赖多层接力） | Mistral / Gemma 局部层 | 支持环形滑窗驱逐的 PagedAttention 后端 |
| **MLA** | 联合低秩 $c_t^{KV}$ + 解耦 $k_t^R$ | $O(S)$（斜率较 GQA 再砍数倍） | 吸收后呈超宽 MQA，算术强度高 | 极强 | DeepSeek-V2 / V3 / R1 | FlashMLA（Prefill 展开 + Decode 吸收双路径） |
| **GDN** | 固定 2D 状态矩阵 $S_t$（**无 KV**） | **$O(1)$ 常数** | **$O(1)$ 恒定**（1K 与 256K 一致） | 中等（受固定容量上限约束） | Qwen4 线性层 / DeltaNet 系列 | FLA Triton 核（Prefill 分块 WY + Decode 递归更新） |
| **3:1 Hybrid (GDN+QSA)** | 3/4 层 $O(1)$ 状态 + 1/4 层 **FP8 KV** | $O(S/4)$ + FP8 再砍半（等效 **`1/8`**） | 3/4 层 $O(1)$，1/4 层 FP8 低带宽 | **强**（1/4 全注意兜底精确检索） | **Qwen4-35B-A3B** / Jamba / MiniMax-01 等混合系 | **混合状态管理器**（Paged KV + 递归状态 Slot + 投机回滚快照） |

### 2. 单卡 48 GB RTX 4090 工程实测账本（以 Qwen4-35B-A3B-FP8 为例）

脱离硬件实测谈架构选型容易流于纸面。观察我在单张 **48 GB 扩容版 RTX 4090（SM89）** 上部署与优化 **Qwen4-35B-A3B-FP8** 的真实显存与延迟账本，可以直观看到 3:1 Hybrid + FP8 KV + Engram Offload 叠加后的系统级威力：

1. **极限显存预算里的生存空间**：35B FP8 主干权重加载完毕即占用约 **`36.5–38.2 GiB`**，叠加 CUDA Graph 与运行期工作区后，48 GB 显存仅剩 **`~7–9 GiB`** 留给上下文状态。正因为 **Engram 大表被剥离至主机锁页内存**、**30 层 GDN 不随长度增长**、且仅剩的 **10 层 QSA 开启 `--kv-cache-dtype fp8`** 将每 token KV 字节再砍半，这区区 `~7–9 GiB` 剩余显存竟然直接撑出了 **`230K–304K tokens`** 的可用 KV 容量！
2. **49K 长上下文下注意力几乎“隐身”**：在平均输入 `35.5K`、峰值 `49K` 的多轮编码长对话稳态负载下，全程 **0 抢占（Zero Preemption）**；Torch Profiler 实测显示，**全部 40 层注意力（30L GDN + 10L QSA）合计耗时仅 `0.70 ms/step`，仅占整步解码延迟的 `4.7%`**——相比之下，真正主导耗时的反而是路由 MoE 与主干 BF16 线性投影，长上下文曾经最致命的 Attention 带宽墙已被彻底消化。
3. **单卡跑通 256K 极限长度**：在极限长上下文探针测试中（约 `251K` 输入 + `4.7K` 输出，总长接近 `256K`），单张 48 GB RTX 4090 依然平稳完成全链路推理而未触发 OOM。

### 3. 为什么 3:1 混搭比例成为当下工程甜点？

把 Hybrid 比例拉极端来看就能理解 `3:1` 的设计平衡点：
- **若比例偏向 `1:1`**：全注意力层仍占一半，单卡 48 GB 可用 KV 容量立即腰斩，长上下文抢占与带宽压力重新抬头；
- **若比例过度激进（如 `7:1` 或全线性）**：全注意力全局校验节点过于稀疏，多跳精确检索、代码跨文件符号回溯与长上下文复杂指令遵循开始出现可感知退化；
- **`3:1` 配合 FP8 KV 与 HyperConnection**：用 **3/4 层 GDN** 吸收绝大部分局部语义组合与长程平滑记忆，每 3 层插入 **1 层 QSA** 做一次无损全局重校准，同时将全网 KV 线性斜率压至纯全注意力的 **`1/8`**（`1/4` 层数 × `1/2` FP8 字节），在长上下文容量、低延迟与精确召回三者之间落在了极优的工程甜点上。

::: warning 工程延伸：Hybrid 架构给推理引擎带来的新挑战
Hybrid Attention 省下了海量显存，但也打破了传统推理引擎“一切状态皆可按页自由切片”的假设，带来了两项新的系统工程复杂度：
1. **前缀缓存（Prefix Caching / RadixAttention）**：全注意力 QSA 的历史 KV 可以按 16-token Block 粒度直接命中复用；但 GDN 的状态矩阵 $S_t$ 是原地不可逆覆盖更新的，若想在共享前缀后分叉复用，引擎必须在固定 Block 边界显式保存 **递归状态快照（State Checkpoint）**，在显存占用与缓存命中粒度之间做权衡；
2. **投机解码（MTP）状态回滚**：当 MTP 一次送入 $M = K + 1$ 个 token 验证但中途拒绝了后半段草稿时，QSA 只需回退 KV 长度指针，而 GDN 必须确保被拒绝 token 对 $S_t$ 造成的写入能够准确回退到最后一个被接受位置（例如先在临时槽位演进并仅提交接受位对应的状态快照），否则会导致隐蔽的上下文漂移。
:::

---

## 六、关键机制辨析与工程高频疑难

### 1. 注意力机制与数学稳定性边界

1. **为什么 GDN 的键向量 $k_t$ 通常要施加 $L_2$ 归一化，且步长 $\beta_t$ 需要限定范围？**  
   观察状态转移算子 $I - \beta_t k_t k_t^T$ 的特征值：在与 $k_t$ 正交的子空间上特征值恒为 `1`，沿 $k_t$ 方向的特征值为 $1 - \beta_t \|k_t\|_2^2$。只有对 $k_t$ 做 $L_2$ 归一化（$\|k_t\|_2 = 1$）并约束 $\beta_t \in (0, 2)$（常见经 Sigmoid 取 $(0, 1)$ 或 $2\sigma(\cdot) \in (0, 2)$），才能保证特征值绝对值不超过 `1`；一旦 $\|k_t\|_2$ 失控放大，连乘数百步后状态矩阵 $S_t$ 会迅速指数发散导致数值溢出。
2. **MLA 在训练与 Prefill 阶段为何往往“反吸收”（显式展开），而 Decode 阶段必须“矩阵吸收”？**  
   本质由 Roofline 算术强度决定。Decode 是极端 Memory-Bound，瓶颈在从 HBM 读取历史 KV 的字节数；矩阵吸收后每个 token 仅搬运窄向量 $(c_j^{KV}, k_j^R)$，且 $n_h$ 个 Query 头高度复用同一份缓存，带宽压缩数倍。而长序列 Prefill 是 Compute-Bound，瓶颈在注意力 GEMM FLOPs：吸收形态下点积维度是较大的 $d_c$（如 `512`），展开为标准 $K, V$ 后点积维度降回 $d_h$（如 `128`），在相同 FlashAttention 分块流水线下算力成本更低。
3. **SWA 与 GDN 都是单层常数显存，两者的本质差异在哪里？**  
   SWA（滑窗注意力）是**硬截断的精确局部缓存**：窗口 $W$ 内每个历史 token 的原始 K/V 完整无损，但一旦滑出第 $W+1$ 步就彻底丢弃，跨越窗口只能靠多层隐状态接力。GDN 则是**软压缩的全局关联记忆**：任意早期的历史键值只要未被后续同方向键覆写或完全衰减，就始终以低秩叠加形态留在 $S_t$ 中，单层即可维持长程语义脉络，但代价是无法像全注意力那样逐 token 无损隔离。

### 2. Qwen4 混合组件与单卡部署工程边界

4. **PLE / Engram 放在 CPU 锁页内存，在高吞吐解码（如 284 tok/s）下会打满 PCIe 带宽吗？**  
   定量核算即可打消顾虑：以 `K=6` 单步平均推进 `~5.7` 个 token、吞吐 `284 tok/s`（约 `50` 个解码步/秒）为例，每步只需按极少数 token ID 取出轻量记忆行并经异步 DMA 拷入 GPU，单次搬运仅数 KB 至数十 KB，折合 PCIe 有效吞吐不到 **几十 MB/s**——相对 PCIe Gen4 x16（单向约 `25–28 GB/s`）占比不足千分之一。在单卡正式 Trace 中，整步 Engram 异步拷贝与门控融合实测仅占 **`4.6 µs/step`（`0.03%`）**，完全不构成带宽或延迟瓶颈。
5. **在单张 48 GB GPU 上，如何直观估算混合架构与 FP8 KV 共同带来的容量倍增？**  
   回到第二节公式 $\text{KV Bytes} = 2 \cdot L_{\text{attn} } \cdot n_{\text{kv} } \cdot d_h \cdot S \cdot \text{bytes}$。若 40 层全部使用全注意力 + BF16 KV，仅 1 条 256K 序列就会迅速突破 48 GB 单卡剩余的 `~7–9 GiB` 预算；切换为 `30L GDN + 10L QSA` 后，线性增长层数 $L_{\text{attn} }$ 直接缩至 **`1/4`**，再叠加 `--kv-cache-dtype fp8` 将 `bytes` 从 `2` 降至 `1`，单 token 线性 KV 开销降至纯全注意力 BF16 的 **`1/8`**，这正是单卡在扣除 `~37 GiB` 权重后仍能腾出 **`230K–304K tokens`** 可用 KV 容量并实测跑通 256K 的数学底座。
6. **为何不能对所有未融合小算子“见一个融一个”（以 `shared_expert` 辅助流为例）？**  
   在 Qwen4-35B-A3B 的细粒度 MoE 层中，BF16 `shared_expert` 运行在独立辅助 CUDA Stream 上，与主计算流的 `fused_moe_kernel` 并发执行。Profiling 核查显示，其激活算子高达 **`98.6%`** 的执行时间被主计算流完全重叠隐藏。对此类已被硬件并发完美掩盖的算子做激进融合，不仅增加内核维护复杂度，对端到端墙钟延迟几乎零收益——优化优先级必须始终锚定在 **关键路径（Critical Path）** 的显性耗时大头上。
7. **面向不同业务场景，如何在 GQA、MLA 与 3:1 Hybrid 之间做架构与部署权衡？**  
   - **追求推理生态最简、上下文集中在 32K 以内**：**GQA + FP8 KV** 依然是最稳妥的工业基线，PagedAttention、Prefix Caching 与各类投机解码后端零摩擦即开即用；
   - **超大并发长上下文 + 要求全层无损精确检索**：**MLA**（配合 FlashMLA 吸收内核）在保持全层 Softmax 精确召回的同时把 KV 显存斜率压至 GQA 的数分之一，极具高并发吞吐优势；
   - **极限长上下文（128K–1M）或显存严格受限（如单卡 / 边缘侧部署大参数稀疏模型）**：**Hybrid Attention（如 3:1 GDN + QSA）+ FP8 KV** 凭借 3/4 层 $O(1)$ 状态与 1/4 层精确检索兜底，在容量与长程延迟上拥有压倒性优势，只需在推理引擎侧补齐递归状态快照与投机回滚支持即可释放全部潜力。

---

## 七、延伸阅读（站内关联专题）

本文聚焦模型结构与 Attention 演进主线；关于支撑上述架构在真实 GPU 上跑出极限吞吐的底层硬件、量化核函数与投机解码机制，可结合以下站内笔记与实战复盘形成完整知识闭环：

- **GPU 微架构与 FlashAttention 内核协同**：[NVIDIA GPU 架构演进、Tensor Core 矩阵乘指令与 FlashAttention 协同优化全景](/notes/inference/gpu-arch-gemm-flashattention)
- **低比特浮点编码与量化算子（FP8 / NVFP4 / Marlin）**：[大模型低比特量化全景：从 IEEE 754 浮点编码到 FP8 / NVFP4 核函数与工程权衡](/notes/inference/llm-quantization-ieee754-kernels)
- **投机解码范式、无损证明与 vLLM V1 源码**：[主流投机解码全景深度解析：范式演进、无损数学验证、Roofline 边界与 vLLM V1 源码实现](/notes/inference/speculative-decoding-panoramic-vllm)
- **单卡 48 GB RTX 4090 全链路工程落地**：[Qwen4-35B-A3B-FP8 原生 MTP 投机解码单卡推理优化（vLLM PR #73269）](/projects/qwen4-mtp-vllm-sm89)
