---
title: "Attention 后端选型、低比特量化、多卡并行（TP/DP/EP/PP）与 P/D 分离"
date: 2026-12-16
summary: "深入对比主流 Attention 后端与 Split-KV、权重量化与精度权衡、TP/DP/EP/PP 横向扩展组合以及 Prefill-Decode 分离代价。"
tags:
  - "Attention"
  - "Split-KV"
  - "量化"
  - "TP/DP/EP/PP"
  - "P/D分离"
featured: false
order: 5
---
# Attention 后端选型、低比特量化、多卡并行（TP/DP/EP/PP）与 P/D 分离

## Attention backend 

参考课程：[Zero-to-SGLang · 第1章 注意力后端](https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part3/%E7%AC%AC1%E7%AB%A0_%E6%B3%A8%E6%84%8F%E5%8A%9B%E5%90%8E%E7%AB%AF.md)

首先区分3个概念

| 概念 | 回答的问题 | 例子 |
| --- | --- | --- |
| Attention 机制 | 模型采用怎样的注意力结构？ | MHA、GQA、MLA |
| Attention kernel | 一段具体的 GPU 程序怎样执行计算？ | 分块矩阵乘法、融合 Softmax、分段读取 KV |
| Attention backend | 推理引擎怎样准备输入，并调用适合当前阶段的 kernel？ | SGLang 的 FlashInfer、Triton、FA3 后端 |

**backend 是模型执行与具体计算实现之间的一层适配**。对于固定的模型结构，切换兼容的后端通常是在改变执行方式，模型本身的 Attention 结构和训练参数不会随之改变。

具体可以分成三件事：

1. 准备需要的数据：比如不同长度请求，需要告诉kernel每个请求长度，还需要处理多长，历史kv在哪里这些元数据
2. 处理kv cache读写
3. 调用适合当前路径的计算实现，比如prefill一次处理很多个，decode一次处理一个


![图 1](/images/attention-quant-parallel-pd/img-1.png)

这些职责也能对应到 SGLang 的 [`AttentionBackend`](https://github.com/sgl-project/sglang/blob/1d019ce1c85e11ff2f425344e66f446b106f6074/python/sglang/srt/layers/attention/base_attn_backend.py) 接口：`init_forward_metadata` 准备本轮共享的元数据，`forward_extend` 和 `forward_decode` 分别执行追加多个 token、逐步生成时的 Attention，具体实现中再处理 KV 读写和 kernel 调用。

不同后端都要完成这些职责，但组织数据、执行计算和利用 GPU 硬件的方式不同。因此，适合长输入的实现，在逐个生成 token 时未必最合适；适合某种模型或 GPU 的实现，也未必适合另一种。这就引出了下一节的问题：为什么需要不同的后端，又应该根据什么来选择？


### 为什么需要不同的后端

因为不同阶段需求不同

像是prefill是计算受限，decode是显存带宽受限

![图 2](/images/attention-quant-parallel-pd/img-2.png)

计算强度就是说明当前算法每搬运一个byte需要进行多少float的运算，纵轴是总性能上限能达到多少flops，但是应该显存带宽是一定的，所以当计算强度小时，在该算法总带宽下带来的计算次数不足以达到硬件上限，就是那条斜线，此时是显存带宽受限；当某个计算强度很大的算法，当前的显存带宽所带来的计算次数超过了硬件上限时，就是那条横线，此时就是计算受限；这也分别代表了decode阶段和prefill阶段，因为一个串行一个并行，decode天然计算强度低

| 阶段 | 单个请求本轮的 Query 数量 | Attention 优化重点 |
| --- | --- | --- |
| Prefill | 通常较多，也可能按 chunk 分批执行 | 常见瓶颈为 compute-bound（计算受限）；复用片上数据，减少中间矩阵读写 |
| Decode | 普通自回归生成通常为 1 | 常见瓶颈为 memory-bound（显存带宽受限）；高效读取历史 KV，降低小任务的调度开销 |

这里描述的是常见瓶颈。实际瓶颈还取决于 Query 数量、上下文长度、batch 大小、GPU 和后端实现，需要通过测量确认。

![图 3](/images/attention-quant-parallel-pd/img-3.png)

如图，Prefill 中有较多 Query 可以共用一块 KV，更容易摊薄读取成本。Decode 中 Query 很少，GPU 可能没有足够的并行任务。因此，Decode kernel 常会把较长的 KV 序列拆成多段，分别计算局部结果，再结合各段的 Softmax 归一化信息合并输出。

### split-KV

**Decode kernel 常会把较长的 KV 序列拆成多段，分别计算局部结果，再结合各段的 Softmax 归一化信息合并输出。**

这类方法通常称为 split-KV。它增加了并行度，提高GPU利用率，但也引入了局部结果和合并开销；上下文较短或 batch 已经很大时（i.e.GPU利用率已经趋近饱和），拆得更多未必更快。由此也可以理解：同一个后端在不同请求长度和并发下，表现可能不同。

![图 4](/images/attention-quant-parallel-pd/img-4.png)

#### 模型的 Attention 结构不同

MHA 为每个注意力头保留各自的 K、V；GQA 让多个 Query 头共享一组 KV 头。MLA 则采用低维 latent 表示等方式保存历史状态，缓存格式和计算路径进一步发生变化。

这些结构决定了后端要处理的 head 数量、head dimension 和缓存布局。一个适合标准 MHA/GQA 的 kernel，不能仅靠更换名称就用于 MLA。反过来，MLA 专用后端也无法把普通模型直接变成 MLA 模型。

除此之外，滑动窗口、特殊 mask、投机解码的验证树和不同 KV 数据类型，都可能要求后端提供额外能力。先确认支持所需功能，再讨论性能，否则一个单独测试中很快的 kernel，可能无法执行实际服务里的请求。

#### GPU 架构不同

Attention 的计算会用到 GPU 的显存带宽、片上存储和矩阵计算单元。不同 GPU 架构的能力不同，能使用的指令也不同。

例如，Hopper 提供了 TMA 数据搬运和 WGMMA 矩阵乘法等能力，kernel 可以据此组织更高效的异步流水线。为这些能力设计的实现，不能假设在所有 GPU 上都能获得同样收益。CUDA、编译器及依赖库版本也会影响实际可用的路径。

因此，选择后端要同时考虑 模型结构、请求形状与硬件能力。


### 四种主要后端的原理与取舍

下面按照课程大纲，介绍 FlashInfer、Triton、FlashAttention 3 和 FlashMLA。

先看它们在实现链路中的位置。模型中的 Attention 调用 SGLang 后端，后端准备元数据并连接具体计算实现，最终由 GPU 执行 kernel。其中，[FlashInfer](https://docs.flashinfer.ai/) 是 kernel 库，[Triton](https://triton-lang.org/main/index.html) 是编写和编译 GPU 程序的工具，FA3 与 FlashMLA 则提供针对特定计算与硬件的 Attention 实现。SGLang 为这些能力提供后端适配，所以它们都能作为后端选项出现。

![图 5](/images/attention-quant-parallel-pd/img-5.png)

#### [FlashAttention](https://arxiv.org/abs/2205.14135)核心思想：分块与融合

这个核心思想出自[FlashAttention 论文](https://arxiv.org/abs/2205.14135)。论文指出，传统 attention 会把完整的注意力矩阵存储到 GPU 的 HBM 上，引发大量 HBM 读写，使运行速度被显著拖慢。据此提出了 IO-aware 的精确注意力算法，这一思路影响深远。

先看朴素实现怎样计算 Attention：对于每一行 Query，算出它与各个 Key 的得分，把整张分数表写进 GPU 显存；接着读回来做 Softmax，把得分变成权重，再用这些权重对 V 加权求和。序列长度为 n 时，完整分数表有 n × n 个位置。因果 mask 会屏蔽未来位置，但直接保存整张表的实现仍然会分配这块空间。

![图 6](/images/attention-quant-parallel-pd/img-6.png)

**就是分块计算，在加上online softmax = flash attention**


#### flashatten缺点

![图 7](/images/attention-quant-parallel-pd/img-7.png)

1. 一个头一个thread block，并行度不够
2. 通信开销增大


#### 升级版FlashAttention2

![图 8](/images/attention-quant-parallel-pd/img-8.png)

- **FlashAttention-1** 是外层遍历 KV、内层遍历 Q（会导致中间输出 `O` 反复读写 HBM）；
- **FlashAttention-2** 改为**外层并行 Q 块、内层遍历 KV 块**，`Q` 和 `acc` 全程驻留片上，只在最后写一次 `O`。

> 工程对照：vLLM v1 的 Triton Attention 底层内核（`kernel_unified_attention`）在 Prefill 阶段即采用 FlashAttention-2 式的组织方式——**外层按 Q 块和 KV head 做 GPU 线程块并行，内层 `for` 循环按 `TILE_SIZE` 分块流式遍历 Paged KV Cache 并做 online softmax**。在 `prefill_tile.py` 调优时并未改动数学逻辑与调度器，而是增大外层线程块处理的 `BLOCK_M`（对应 `BLOCK_Q`）与内层每趟读取的 `TILE_SIZE`。

---

顺带一提：什么时候会打破“只按 Q 块并行”？

在纯 Decode 且并发请求少的时候（`max_seqlen_q == 1` 且 `num_seqs <= seq_threshold_3D`），外层 Q 块太少喂不饱 GPU，原版 `unified_attention` 会开启 `IS_3D=True`（triton_unified_attention.py · L969–1011），**连内层的 KV 序列也拆成多段（`NUM_SEGMENTS_PER_SEQ`）并行算**，最后多起一个 `reduce_segments` 内核归约（也就是 **FlashDecoding / Split-KV** 的思路）。而我们的 Prefill 优化走的是纯 2D 路径（`IS_3D=False`）。


#### FlashAttention 3：利用 Hopper 的异步能力

FlashAttention 3，简称 FA3，在分块 Attention 的基础上进一步利用 Hopper 的硬件能力。其主要思路是使用 TMA 和异步矩阵乘法，让数据搬运、矩阵计算与 Softmax 尽可能交叠执行，减少各个阶段之间的等待。相关设计可参见 [FA3 作者的原理介绍](https://tridao.me/blog/2024/flash3/)。

可以把它理解为一条流水线：处理当前数据块的同时，准备后续数据块，让计算单元不必每次都等搬运全部完成。FA3 还包含低精度计算方面的优化，但是否使用这些路径，需要看后端与数据类型的具体配置。

![图 9](/images/attention-quant-parallel-pd/img-9.png)

其优势是在支持的硬件与计算形状上，提高矩阵计算和搬运的利用率。限制也来自这种专门优化：GPU 架构、软件版本、head dimension 和功能支持都需要匹配，不能把 Hopper 上的结果直接推广到其他 GPU。

在 SGLang 中，`fa3` 通过 [`FlashAttentionBackend`](https://github.com/sgl-project/sglang/blob/1d019ce1c85e11ff2f425344e66f446b106f6074/python/sglang/srt/layers/attention/flashattention_backend.py) 接入，具体 kernel 还会根据设备和执行模式选择。因此，阅读它的性能数据时，需要同时确认实际执行的是哪条路径。


#### FlashInfer：围绕推理服务组织计算

**FlashInfer 是面向推理的 kernel 库**。上一节的分块与融合，解决了中间矩阵搬运的问题；到了推理服务，还要解决另一个问题：**每个请求要读多少 KV、KV 的数据放在哪里，以及怎样把这些大小不一的计算任务分给 GPU。**

![图 10](/images/attention-quant-parallel-pd/img-10.png)

主要做三件事：

1. Find：找数据，找散布在各处的物理kv块
2. Plan：尽可能拆分成并行执行，比如用split-kv拆分长kv
3. Run：按plan进行读取计算合并


FlashInfer 的优势具体体现在：**按实际长度处理变长请求，直接读取分页 KV，组织长短不一的并行任务，并让兼容的模型层复用准备工作。**

缺点就是这种按需增加的内容让准备和索引时间变长，短kv用splitkv反而会变差


#### Triton：用编译器实现可调整的 GPU kernel

Triton 是编写 GPU 程序的语言和编译器。开发者使用接近 Python 的语法，描述数据块、加载、矩阵运算和输出，再由编译器生成 GPU 代码。因此，SGLang 的 `triton` 后端指的是使用 Triton 编写的一组 Attention 实现，Triton 本身并不是一种新的 Attention 公式。


在 SGLang 的 [`TritonAttnBackend`](https://github.com/sgl-project/sglang/blob/1d019ce1c85e11ff2f425344e66f446b106f6074/python/sglang/srt/layers/attention/triton_backend.py) 中，Prefill 和 Decode 使用不同的计算入口。其 Decode 实现会组织分段 KV 计算与结果合并；开发者可以通过调整 block 大小、线程组织和分段策略适配不同形状。官方的 [Fused Attention 教程](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) 也展示了分块 Attention 如何用 Triton 表达。


#### FlashMLA：适配 MLA 的缓存与 Decode

FlashMLA 面向 Multi-head Latent Attention。这里需要先区分两件事：MLA 的缓存压缩来自模型结构，FlashMLA 则负责高效执行这种结构下的 Attention。

在常见的 MLA Decode 路径中，模型使用缓存中的 latent 表示参与 Attention，而不是始终把每个历史 token 展开成标准 MHA 的完整多头 K、V。FlashMLA 结合这种数据布局、paged KV Cache 和任务调度，组织计算；较长的 KV 序列也可以分段处理，再合并局部输出。

![图 11](/images/attention-quant-parallel-pd/img-11.png)

其优势是针对 MLA 的数据特点优化读取和计算，适合支持的 MLA 模型与硬件组合。限制是模型结构、缓存维度、page size 和数据类型需要满足实现要求；它不是普通 MHA/GQA 模型的通用替代。可用能力应结合 [FlashMLA 项目说明](https://github.com/deepseek-ai/FlashMLA) 与 SGLang 集成版本确认。

当前 SGLang 的 [`FlashMLABackend`](https://github.com/sgl-project/sglang/blob/1d019ce1c85e11ff2f425344e66f446b106f6074/python/sglang/srt/layers/attention/flashmla_backend.py) 主要在 Decode 等路径调用 FlashMLA kernel，而普通 `EXTEND` 会调用继承的 Prefill 实现。这也说明，一个 backend 可以组合多种 kernel，后端名称不等于每个阶段都使用同一种实现。

#### 4.6 放在一起比较

| 后端 | 主要思路 | 优势 | 主要取舍 |
| --- | --- | --- | --- |
| FlashInfer | 面向变长请求和分页 KV，先组织任务再执行适合的 kernel | 推理服务适配较完整，覆盖多种执行路径 | 元数据与计划有开销，依赖和功能支持需匹配 |
| Triton | 用 GPU 编译器表达分块、融合及分段 Attention | 易于阅读、调整和扩展 | 性能依赖编译与调优，首次编译有成本 |
| FA3 | 分块 Attention 加上 Hopper 异步流水线 | 支持场景下能充分使用硬件能力 | 硬件及计算形状限制较强 |
| FlashMLA | 围绕 MLA latent 缓存布局组织读取、计算与调度 | 适配 MLA 特有的计算与存储方式 | 适用模型和缓存格式受限，Prefill 与 Decode 路径可能不同 |

理解这张表时，可以先问自己：当前需要解决的是服务输入组织、kernel 开发、硬件利用率，还是 MLA 专用计算？四种后端的出发点不同，因此不适合脱离场景排出一个固定名次。


###  怎样选择与验证后端

#### 5.1 先筛选兼容的实现

开始比较之前，先确认模型属于 MHA/GQA 还是 MLA，使用哪种 GPU 与 KV 数据类型，以及是否启用滑动窗口、投机解码或其他特殊功能。满足这些条件的后端，才值得继续测量。

未手动指定 `--attention-backend` 时，SGLang 会根据硬件和模型配置尝试自动选择。这个选择适合作为初始基线；可用后端、默认规则和功能矩阵会随版本变化，部署时应查阅 [Attention Backend 官方文档](https://docs.sglang.io/docs/advanced_features/attention_backend)。文档也列出了更多专用后端，本章围绕课程大纲中的四种实现建立理解基础。

在安装了对应依赖、硬件与模型兼容的环境中，可以通过以下方式指定后端：

```bash
python3 -m sglang.launch_server \
  --model-path Qwen/Qwen3-0.6B \
  --attention-backend flashinfer
```

SGLang 还提供 `--prefill-attention-backend` 和 `--decode-attention-backend`，允许兼容的实现分别负责两个阶段。这样可以利用不同 kernel 的优势，但也需要满足共享 KV 布局及功能支持要求，不能随意拼接任意后端。

#### 5.2 比较实际请求的体验

后端切换后，应在相同模型、硬件、KV 数据类型、请求长度、并发和其他执行设置下比较，并在预热完成后采集结果。否则，测到的差异可能来自其他配置。

可以延续 Part I 的 Benchmark 方法，分别观察：

- TTFT：长输入的 Prefill 是否变快，以及请求排队是否影响首 token 延迟。
- TPOT / ITL：Decode 的逐步生成是否变快。
- 吞吐和显存占用：高并发下是否能稳定完成更多请求，不同 kernel 的 workspace 是否增加占用。
- 正确性：采用固定输入及合适的数值比较或任务评测，确认后端切换没有引入错误。

例如，长输入、短输出的服务可能更关注 Prefill 和 TTFT；短输入、长输出的服务则更容易观察到 Decode 的逐步生成耗时。同一个后端在两种服务中得到不同结果，是可以预期的。


## 量化

#### vllm出的llmcompressor，一个模型量化的sota库，直接用，可以学习一下https://github.com/vllm-project/llm-compressor/blob/main/README.zh.md

W x_1 A x_2：代表权重用x_1 bit存储，激活值用x_2 bit存储

| 格式 | 每个数占用 | 最多能表示的值 | $\pi$ 被记成 | 误差 |
| --- | --- | --- | --- | --- |
| FP32 | 32 位（4 字节） | 约 43 亿个 | 3.1415927 | 小于 0.0000001 |
| FP16 | 16 位（2 字节） | 65,536 个 | 3.140625 | 约 0.001 |
| FP8（E4M3） | 8 位（1 字节） | 256 个 | 3.25 | 约 0.11 |
| FP4（E2M1） | 4 位（半字节） | 16 个 | 3 | 约 0.14 |

量化保留模型结构，只改变数值表示。权重、激活和 KV Cache 可以分别选择精度，组合起来就是不同的量化方案，也就是混合精度。方案名常用 W、A 记号：W 指权重（weight），A 指激活（activation），后面的数字是位数。例如 W4A16 是权重 4 位、激活 16 位，W8A8 是两者都用 8 位。常见方案如下：

| 方案 | 权重 / 激活 | 常见标签 | 含义 |
| --- | --- | --- | --- |
| W4A16 | INT4 / BF16 | `-AWQ`、`-GPTQ-Int4` | 只量化权重，计算前反量化回 BF16；省显存和权重读取，精度最稳 |
| W8A8-FP8 | FP8 / FP8 | `-FP8`、`-FP8-dynamic` | 权重和激活都量化，直接用 FP8 Tensor Core 做矩阵乘（Ada / Hopper / Blackwell） |
| W8A8-INT8 | INT8 / INT8 | `-W8A8` | 同上，改用 INT8 Tensor Core，适合不支持 FP8 的 GPU |
| NVFP4 | FP4 / FP4 | `-NVFP4` | W4A4，Blackwell 原生支持；更早的 GPU 上 SGLang 退回 W4A16 计算 |
| MXFP4 | FP4 / 视实现而定 | `mxfp4` | 另一种 4 位浮点格式，gpt-oss 的 MoE 专家权重使用它 |
| FP8 KV Cache | — | `--kv-cache-dtype fp8_e4m3` | KV Cache 的精度不在 W/A 记号里，要单独指定 |


#### 浮点、整数与缩放系数

先看几种常见格式的位是怎么分配的。图 1 中条的长度就是位数：

![图 12](/images/attention-quant-parallel-pd/img-12.png)


整数格式（INT8、INT4）的刻度则是均匀的，但它本身表示不了 0.3 这样的小数。量化时需要配一个缩放系数 scale。在不带零点偏移的情况下，可以写成：

$$x \approx q \times s$$

其中 $q$ 是存下来的整数，$s$ 是 scale。例如，$s = 0.5$ 时，INT4 的 −8 到 7 就对应 −4.0 到 3.5，相邻刻度相差 0.5。scale 通常用较高精度保存，由一组数共享。

FP8、FP4 的表示范围也有限，因此同样常配 scale，将一组数缩放到可表示的范围内。

![图 13](/images/attention-quant-parallel-pd/img-13.png)

#### 范例：一个 8B 模型量化后有多大

存储开销可以直接按参数量和位数估算。一个 8B 参数的模型，如果所有参数都用同一种格式保存：

- FP16 / BF16：8B × 2 字节，约 16 GB。
- FP8：8B × 1 字节，约 8 GB。
- INT4：8B × 0.5 字节，约 4 GB。

实际下载的量化 checkpoint 往往比这个估算更大。以 Qwen3-8B 为例，它约有 8.19B 参数，Hugging Face 上四个版本的 safetensors 文件总大小如下：

| 版本 | Hugging Face 仓库 | 按位宽估算 | 实际大小 |
| --- | --- | --- | --- |
| BF16 | `Qwen/Qwen3-8B` | 16.4 GB | 16.38 GB |
| FP8 | `Qwen/Qwen3-8B-FP8` | 8.2 GB | 9.44 GB |
| INT4（AWQ） | `Qwen/Qwen3-8B-AWQ` | 4.1 GB | 6.10 GB |
| NVFP4 | `nvidia/Qwen3-8B-NVFP4` | 4.1 GB | 6.40 GB |

多出来的空间主要用在两处。首先，embedding 和输出层 lm_head 保留了 16 位，合计约 12.4 亿参数，占约 2.49 GB。

其次，量化权重还要附带 scale 等信息。AWQ 版本每 128 个权重共享一组 scale 和 zero point，合计约 0.14 GB；NVFP4 每 16 个权重就有一个 FP8 scale，合计约 0.43 GB。分组越小，附加的存储开销越大。

![图 14](/images/attention-quant-parallel-pd/img-14.png)

![图 15](/images/attention-quant-parallel-pd/img-15.png)

**输入变长后，量化带来的加速逐渐缩小**。FP8 从 1.84 倍降到 1.19 倍，AWQ-INT4 从 1.76 倍降到 1.02 倍，几乎追平 BF16。这是 **因为输入越长，Prefill 和长 KV 序列上的 Attention 占用的时间越多，权重读取的占比随之下降。** Prefill 更受计算吞吐限制：W4A16 只减少了权重读取，矩阵乘仍是 BF16，收益很小；**FP8 连激活也进行了量化，可以用 FP8 Tensor Core 加速矩阵乘，因此还能保留一部分加速。**


### 代价：用精度换吞吐

第 3 节的提速来自更少的位数，代价是更粗的刻度。量化本质上是一次取舍：吞吐上去了，精度可能下来。这一节看精度损失从哪里来，以及怎么发现它。

#### 舍入误差与离群值

除了 π 例子中的舍入误差，共享 scale 还会受到**离群值（outlier）的影响**。以**按最大绝对值选择 scale 为例**，组内一个**特别大的数会增大 scale，使其余小数值的差异难以保留**，甚至都被舍入成 0。

![图 16](/images/attention-quant-parallel-pd/img-16.png)

图 6 中，把离群值单独处理后，其余数值就可以使用更小的 scale，保留更多细节。常见方案缩小分组（如 NVFP4 每 16 个数一个 scale，FP8 block-wise 每 128×128 一块）、按通道或按 token 分配 scale，都是为了减少这类误差。

权重固定，可以离线选择 scale；激活随输入变化，还可能出现数值很大的通道，量化时更难处理，压到 4 位通常需要更细的分组。

误差会传入后续层，量化后的 KV Cache 也会被后续 token 反复读取。接下来通过评测，观察它们对最终输出的影响。

#### 4.2 怎么发现掉点

评测量化后的模型时，固定评测集、prompt 模板和采样参数，只改变量化方式，再对比前后的得分，就可以观察量化对任务表现的影响。

Qwen 官方在 [Qwen3-8B-AWQ](https://huggingface.co/Qwen/Qwen3-8B-AWQ) 和 [Qwen3-32B-AWQ](https://huggingface.co/Qwen/Qwen3-32B-AWQ) 的模型页上公布了 BF16 与 AWQ-INT4 的评测对比。下表摘录了部分结果，括号内是量化后的分数变化：

| 模型与模式 | LiveBench | GPQA | MMLU-Redux | AIME24 |
| --- | --- | --- | --- | --- |
| Qwen3-8B，思考模式 | 67.1 → 65.5（−1.6） | 62.0 → 59.0（−3.0） | 87.5 → 86.4（−1.1） | 76.0 → 71.3（−4.7） |
| Qwen3-8B，非思考模式 | 53.5 → 48.9（−4.6） | 39.3 → 35.9（−3.4） | 79.5 → 79.1（−0.4） | — |
| Qwen3-32B，思考模式 | 74.9 → 73.1（−1.8） | 68.4 → 69.0（+0.6） | 90.9 → 90.8（−0.1） | 81.4 → 79.4（−2.0） |
| Qwen3-32B，非思考模式 | 59.8 → 59.8（0） | 54.6 → 53.1（−1.5） | 85.7 → 85.6（−0.1） | — |

Qwen3-8B 在 MMLU-Redux 上最多下降 1.1 分，思考模式下的 AIME24 则下降了 4.7 分。两个评测放在一起，可以看到量化对不同任务的影响程度。在这组结果里，8B 模型的降幅也普遍大于 32B 模型。

分数偶尔还会升高：Qwen3-32B 在思考模式下的 GPQA 得分增加了 0.6 分。评测题量和生成过程的随机性都会带来分数波动。重复运行基线与量化版本，比较各自的均值和波动范围，可以帮助分辨这类小幅变化。

KV Cache 量化也需要覆盖不同难度的任务。SGLang 文档给出的 GPT-OSS-120B 评测中，不同评测集上的变化相差很大：

| 评测集 | KV Cache BF16 | KV Cache FP8 E4M3 | KV Cache FP4 E2M1 |
| --- | --- | --- | --- |
| GSM8K | 0.9161 | 0.9163 | 0.9152 |
| AIME25 | 0.7533 | 0.7667 | 0.3533 |
| GPQA Diamond | 0.5081 | 0.5434 | 0.3202 |

GSM8K 上，FP4 KV Cache 与 BF16 的得分几乎一样；AIME25 上却从约 0.75 降到了约 0.35。同一份文档中的 Qwen3-235B-A22B、DeepSeek-R1-0528，AIME25 降幅约为两成。因此，评测需要覆盖准备部署的模型，以及实际使用中的任务难度和输出长度，才能看清这一方案在目标场景下的表现。

实际评测时，可以按下面的清单检查：

- 选和实际业务接近的评测，覆盖基础任务，以及有难度、输出较长的任务。
- 固定评测条件：数据集版本、few-shot 数量、prompt 模板、采样参数都与 BF16 基线保持一致。
- 多跑几次，先看清波动。记录基线与量化版本的均值和波动范围，判断分数变化是否稳定出现。
- 长上下文单独验证，尤其是量化了 KV Cache 时。
- 性能和精度一起报告。Part I 的 Benchmark 一章提到，对比性能时要固定精度与量化方式；反过来，报告量化带来的加速时，也要同时给出精度结果。

### 5 实战：量化标签与加载模型

#### 5.1 读懂模型下载页上的量化标签

从模型名找到量化标签后，打开 `config.json` 中的 `quantization_config`，或单独的量化配置文件，可以进一步确认格式和分组方式。配置里常见的 group size、dynamic / static、per-tensor / per-channel / per-token，说的都是 scale 怎么分配：多少个数共享一个，运行时现算还是离线定好，按整个张量还是按通道、按 token 共享。

| 模型 | 名字说明了什么 | 配置文件里还能看到什么 |
| --- | --- | --- |
| `Qwen/Qwen3-8B-AWQ` | AWQ 方法产出的 INT4 权重，即 W4A16 | `bits: 4`、`group_size: 128`、`zero_point: true` |
| `Qwen/Qwen3-8B-FP8` | FP8 权重 | `fmt: e4m3`、`weight_block_size: [128, 128]`、`activation_scheme: dynamic`，即激活也在运行时量化为 FP8 |
| `nvidia/Qwen3-8B-NVFP4` | NVFP4，即 W4A4 | 写在 `hf_quant_config.json`：`group_size: 16`、`kv_cache_quant_algo: FP8`，KV Cache 也是 FP8 |
| `openai/gpt-oss-120b` | 名字里没有量化后缀 | `quant_method: mxfp4`，但 Attention、router、embedding 和 `lm_head` 不量化，只有 MoE 专家权重是 MXFP4 |

名字只是线索，配置文件才是依据。

#### 5.2 在 SGLang 中加载量化模型

预量化模型直接指定路径，SGLang 会读取配置选择实现，不要再加 `--quantization`；AWQ 在兼容的 GPU 上还会自动切到更快的 `awq_marlin`。`--quantization fp8` 用于把 BF16 权重在线转成 FP8，适合快速试验。KV Cache 的精度用 `--kv-cache-dtype` 单独指定：

```bash
# 预量化模型
python3 -m sglang.launch_server --model-path Qwen/Qwen3-8B-AWQ
# 在线量化为 FP8
python3 -m sglang.launch_server --model-path Qwen/Qwen3-8B --quantization fp8
# 权重不变，只把 KV Cache 设为 FP8
python3 -m sglang.launch_server --model-path Qwen/Qwen3-8B --kv-cache-dtype fp8_e4m3
```

支持的方法、硬件和参数见[量化官方文档](https://docs.sglang.io/docs/advanced_features/quantization)和 [KV Cache 量化文档](https://docs.sglang.io/docs/advanced_features/quantized_kv_cache)；源码中，所有量化方法登记在 [`layers/quantization/init.py`](https://github.com/sgl-project/sglang/blob/75878f27c88c2ffd296425d94226d0dc9bd42518/python/sglang/srt/layers/quantization/__init__.py)。

## 横向扩展

DP Attention 让不同 GPU 处理不同请求的 Attention，EP 把 MoE 专家分到不同 GPU，PP 则把模型的不同层分开部署。我们先从 TP 的限制讲起，再看这三种方式如何工作。

### TP 的优化空间

TP 的矩阵乘法：每张 GPU 只计算一部分结果，再通过 All-Reduce 等通信操作，把各自的结果合起来，供后续计算使用。

这样的通信在模型内部会反复发生。在常见的 Transformer TP 实现中，Attention 的输出投影、FFN 的输出投影等位置都可能需要通信。生成一个 token 要经过几十层，也就要进行多次跨卡交换。

![图 17](/images/attention-quant-parallel-pd/img-17.png)

因此，增加 TP 卡数能否加速，要看**省下的计算时间能否覆盖新增的通信与调度开销。**


#### KV Cache 的切分极限

在标准多头注意力中，可以沿 head 维度切分 KV Cache，让不同 GPU 保存不同 head 的 KV。GQA 和 MLA 则在模型结构上减少了需要缓存的数据，切分时也有各自的限制。

- GQA：多个 Query head 共用一组 KV head，因此 KV head 比 Query head 少。例如，一个模型有 8 个 KV head，使用 8 路 TP 时，每张卡可以保存一个 KV head。增加到 16 路后，按完整 KV head 切分的方案已经没有更多 head 可分，部分卡就需要保存相同的 KV，每张卡的 KV 占用也就无法再减半。
- MLA：历史信息主要保存为压缩后的 latent 状态，供多个 Query head 使用。它无法直接沿用“每张卡保存不同 KV head”的切法。在复制这份状态的 TP 实现中，同一个请求的缓存会在多张卡上各存一份。

能否继续节省 KV 显存，取决于模型结构和具体实现。GQA 在 KV head 足够时仍然可以切分，MLA 也可以采用其他并行方案；但仅仅增大 TP，未必能让每张卡少存一些 KV。SGLang 的 [DP Attention 文档](https://docs.sglang.io/docs/advanced_features/dp_dpa_smg_guide)介绍了 MLA 缓存重复的问题，以及按请求分配 Attention 的思路。

> 参考图示：[GQA 与 MLA 缓存共享及 TP 切分（zero-to-sglang）](https://github.com/datawhalechina/zero-to-sglang/raw/main/course-material/ch/part3/images/4-2-GQA%E4%B8%8EMLA%E7%BC%93%E5%AD%98%E5%85%B1%E4%BA%AB%E5%8F%8ATP%E5%88%87%E5%88%86.png)

*图 2. 同一请求、同一长度下，增加 GPU 不一定减少单卡 KV。示例采用按 head 切分的 GQA 和复制缓存的 MLA；结构参考* [*GQA*](https://arxiv.org/abs/2305.13245) *与* [*MLA*](https://arxiv.org/html/2405.04434v5#S2.SS1)*。*

接下来先看 DP Attention：如果让各张卡负责不同请求，KV Cache 应该怎样保存？


### DP Attention：按请求切分

#### 3.1 各算各的请求，各存各的 KV

计算 Attention 时，不同请求通常互不依赖。用户甲生成下一个 token，只需要读取甲的历史 KV，用户乙的请求也是一样。既然如此，就可以把这些请求分给不同 GPU，各自完成 Attention。

假设有 4 张 GPU，要处理请求 A、B、C、D。为了看清 KV 的变化，先假设每张卡都能独立完成 Attention，而原来的 TP 方案会在每张卡上保存这四个请求的完整缓存。改用 DP Attention 后，可以这样分配：

| GPU | 原先复制 KV 的 TP 方案 | 改用 DP Attention |
| --- | --- | --- |
| GPU 0 | 保存 A、B、C、D 的 KV | 负责 A 的 Attention，保存 A 的 KV |
| GPU 1 | 保存 A、B、C、D 的 KV | 负责 B 的 Attention，保存 B 的 KV |
| GPU 2 | 保存 A、B、C、D 的 KV | 负责 C 的 Attention，保存 C 的 KV |
| GPU 3 | 保存 A、B、C、D 的 KV | 负责 D 的 Attention，保存 D 的 KV |

这样，请求 A 的 Attention 一直由 GPU 0 计算，历史 KV 也留在 GPU 0，其他三张卡不再需要保存 A 的缓存。B、C、D 同理，原来重复保存 KV 的显存就空了出来。SGLang 的 [v0.4 发布文章](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/)介绍了这一设计。

![图 18](/images/attention-quant-parallel-pd/img-18.png)

*图 3. 对同样四个请求，假设每个 KV 占 1 GB，消除四重复制后总 KV 占用从 16 GB 降至 4 GB。*

#### 3.2 省下的空间能多装多少请求

继续用上面的例子。假设每个请求的 KV 都占 1GB，每张卡有 4GB 显存可用于 KV Cache。原方案中，A、B、C、D 的缓存会占满每张卡的这 4GB。四张卡一共用了 16GB，却只能保存四个不同请求的历史。

改用 DP Attention 后，每张卡只保存自己负责的请求。一张卡能放四个请求，四张卡就能放 16 个，容量变成了原来的四倍。

这个四倍来自例子中的四重复制。如果原来的 KV 已经能通过 TP 均匀切分，就没有这么多重复缓存可以省。实际能多接多少请求，还要扣除 Attention 权重副本、临时缓冲区等显存开销，并考虑请求长短和分配是否均匀。即使显存足够装下四倍的请求，处理这些请求仍然需要计算和通信，吞吐量要通过实际测试来判断。

#### 3.3 Attention 独立，不代表整层没有通信

Attention 算完后，token 还要经过 FFN 或 MoE。这些部分可以继续使用 TP、EP 等方式，因此各张卡仍然需要交换数据。

例如，FFN 使用 TP 时，需要先把各卡的 token 激活整理成 TP 所需的数据布局，计算后再把结果交回负责相应请求的卡。MoE 使用 EP 时，则要把 token 激活发给对应专家所在的卡。这里传输的是当前计算用到的激活和结果，历史 KV 可以继续留在负责 Attention 的卡上。

这也是 DP Attention 与普通 DP 的区别。普通 DP 为每组 GPU 部署一个完整的模型副本，各组可以独立完成推理；DP Attention 则只对 Attention 按请求分工，后面的 FFN 或 MoE 仍可由多组 GPU 协作完成。Attention 本身也可以结合 TP，让一小组 GPU 共同处理一个请求，具体可参见 SGLang 的[大规模 EP 文章](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/)。

### 4 EP：按专家切分

#### 4.1 先回顾 MoE

普通 FFN 中，每个 token 都经过同一套网络。Mixture of Experts（混合专家，MoE）则包含多套专家网络，由 router 为每个 token 选出少数几个专家，再将它们的输出按路由权重合并。

每个专家都是一组训练得到的网络参数，不是人为指定的“数学专家”或“写作专家”。例如，一层有 8 个可路由专家，每个 token 选择其中 2 个，那么计算这个 token 时，只需要运行选中的两套专家网络。

虽然一次只用两个专家，但下一个 token 可能选中另外两个。在专家权重常驻 GPU 的部署中，仍然要为全部专家准备显存。Expert Parallelism（专家并行，EP）就是把这些专家分到不同 GPU 上，让每张卡保存和计算其中一部分。

#### 4.2 专家平分GPU

假设把 8 个专家平均放到 4 张卡上，每张卡保存两个专家：

| GPU | 保存的专家 |
| --- | --- |
| GPU 0 | E0、E1 |
| GPU 1 | E2、E3 |
| GPU 2 | E4、E5 |
| GPU 3 | E6、E7 |

现在，GPU 0 上的一个 token 被 router 分配给 E2 和 E7。这两个专家都在别的卡上，因此需要完成以下步骤：

1. 分发（dispatch）：将 token 的激活发送到 GPU 1 和 GPU 3。
2. 专家计算：GPU 1 用 E2 计算，GPU 3 用 E7 计算。
3. 合并（combine）：将两个专家的结果送回 GPU 0，按路由权重合并，得到这个 token 的输出。

> 参考图示：[EP 分发、计算与合并（zero-to-sglang）](https://github.com/datawhalechina/zero-to-sglang/raw/main/course-material/ch/part3/images/4-4-EP%E5%88%86%E5%8F%91%E8%AE%A1%E7%AE%97%E4%B8%8E%E5%90%88%E5%B9%B6.png)

*图 4. 一次 token 路由：分发激活、执行选中的专家、返回并合并结果。*

一批 token 往往会选中分布在多张卡上的专家，各张卡既要向外发送激活，也要接收其他卡发来的激活，于是形成多对多的数据交换。典型 EP 使用 All-to-All 类通信完成分发与回收，每个 token 只需发送给选中的专家。SGLang 为这个过程提供了专门的通信与计算后端，见 [Expert Parallelism 文档](https://docs.sglang.io/docs/advanced_features/expert_parallelism)。

#### 4.3 负载与通信成本

使用 EP 后，每张卡保存的专家权重少了，但每次经过 MoE，都可能要把 token 激活发到其他卡，再等待结果返回。发往远端专家的数据越多，对 GPU 互联的要求就越高。

另一个问题是负载不均。上面的例子中，每张卡虽然都放了两个专家，但如果一批 token 大多选择 E2，GPU 1 就要处理更多计算，其他卡可能已经算完，却还在等它。判断分配是否合理，需要看各个专家实际接收的 token 数量。

因此，部署 EP 时，除了看专家权重能否装下，还要看分发和回收花了多少时间、计算是否集中在少数专家上。Attention 和 KV Cache 的分配则需要另外安排。

### 5 PP：按流水线切分

#### 5.1 一张卡负责一段模型

除了切分层内的矩阵和专家，还可以把整个模型按层分开。Pipeline Parallelism（流水线并行，PP）把连续的若干层放在一起，称为一个 stage，即流水线阶段。

例如，一个 24 层的模型可以分成三段，分别负责第 1–8 层、第 9–16 层和第 17–24 层。输入先经过第一段，再依次经过第二段、第三段。每一段保存自己负责的层的权重和 KV，完成计算后，将中间激活传给下一段。

一个 stage 可以放在一张 GPU 上，也可以由多张 GPU 协作。先按一段一张卡来理解，这就像工厂流水线：一道工序完成后，把半成品交给下一道工序。跨 stage 的数据传输发生在阶段边界，因此可以将不同 stage 放在不同节点上，再在节点内部搭配其他并行方式。相关介绍可参见 [SGLang PP 文档](https://docs.sglang.io/docs/advanced_features/pipeline_parallelism)。

#### 5.2 代价：流水线气泡

模型分成三段后，如果只让一批数据从头走到尾，三张卡就只能轮流工作：GPU 0 算完交给 GPU 1，GPU 1 算完再交给 GPU 2。每张卡计算时，另外两张都在等待。

这些没有执行有效计算的空档，称为流水线的 bubble（气泡）。模型虽然分摊到了三张卡上，但大部分时间只有一张卡在工作。

要让它们同时忙起来，可以把一批请求拆成多个 micro-batch（微批次）。GPU 0 把第一份交给 GPU 1 后，就开始处理第二份，不用等第一份走完整条流水线。

下面把一批请求分成 A、B、C、D 四个 micro-batch，假设每个阶段处理一份都需要一个时间片，暂不计通信时间：

> 参考图示：[PP 层划分与流水线气泡（zero-to-sglang）](https://github.com/datawhalechina/zero-to-sglang/raw/main/course-material/ch/part3/images/4-5-PP%E5%B1%82%E5%88%92%E5%88%86%E4%B8%8E%E6%B5%81%E6%B0%B4%E7%BA%BF%E6%B0%94%E6%B3%A1.png)

*图 5. 按层划分模型，再让不同请求组成的微批次交错前进；时间与通信条件均为教学假设。*

到时间片 3，A 已经进入第三段，B 在第二段，C 在第一段，三张卡都在计算。时间片 4 也是如此。如果 A、B、C、D 依次走完整条流水线，


需要 12 个时间片；按图 5 中的安排，6 个时间片就能完成。不过，开始时要等数据逐段进入，结束时要等最后几份算完，头尾仍然有气泡。

#### 5.3 micro-batch 收益与代价

micro-batch 也不是越小越好。拆得太小，单次计算量不足，可能无法充分利用 GPU，还会增加调度和通信次数。各个 stage 的耗时也要尽量接近，否则快的阶段处理完后，仍然要等最慢的阶段。

自回归推理还有一个限制：同一请求必须先生成当前 token，才能计算下一个 token。因此，图 5 中的 A、B、C、D 来自不同请求，不能拿同一个请求未来尚未生成的 token 来填满流水线。

PP 能把大模型分段放到更多设备上；请求足够多时，还可以通过多个 micro-batch 让各段同时工作。如果只有一个请求在逐 token Decode，它仍然要依次经过所有 stage，增加 stage 并不保证单 token 延迟更低。

### 6 实战组合方法

前面介绍的几种方式，分配到 GPU 上的对象各不相同：

| 方式 | 按什么分工 | 主要解决什么问题 | 主要代价 |
| --- | --- | --- | --- |
| TP：张量并行 | 同一层的权重与计算维度 | 分摊单层权重和矩阵计算 | 层内频繁通信；切分过细会影响计算效率 |
| DP Attention：注意力数据并行 | 不同请求的 Attention 与 KV | 减少可避免的 KV 副本，让各组处理不同请求 | Attention 权重副本、请求负载均衡，以及与后续层的数据交换 |
| EP：专家并行 | MoE 的不同专家 | 分摊专家权重，让专家计算分布到多卡 | token 分发与回收通信、专家负载不均 |
| PP：流水线并行 | 连续的模型层 | 把整模型按阶段部署到更多设备 | 阶段间传输、流水线气泡与阶段负载不均 |

实际部署时，可以先用 PP 把模型分成几个 stage，再在每个 stage 内安排 Attention 和 MoE：Attention 按请求分配，MoE 按专家分配，部分计算还可以继续使用 TP。计算总卡数时，要先明确每种并行方式使用哪些 GPU；同一组卡可以在 Attention 和 MoE 中承担不同分工，不能直接把所有并行度相乘。

[DeepSeek-V3 技术报告第 3.4 节](https://arxiv.org/html/2412.19437v2#S3.SS4)给出了一个实际部署例子：Attention 使用 TP 和 DP，MoE 使用 EP。选择组合时，也应从当前模型和负载出发：先看哪部分权重或 KV 占满了显存，再看时间主要花在计算、通信还是等待上，据此决定怎样分配 GPU。

## Prefill-Decode 分离


### Prefill 与 Decode 的相互影响

#### 2.1 PD的workload差别

首先我们要明白一个本质：Prefill和Decode的工作负载特性是完全不同的。当来了一个新的请求，Prefill 要先处理这段输入，得到各层的 KV Cache 和首个 token。输入中的许多位置可以一起计算，形成较大的矩阵乘法。

进入 Decode 后，每条请求每轮只处理一个新位置，再生成下一个 token。单轮计算量小了，却仍要读取模型权重和历史 KV，而且这样的计算要反复执行。

因此，长 Prefill 通常更容易受算力限制，小 batch 的 Decode 则更容易受显存带宽限制。

#### 2.2 长 Prefill 带来的停顿

假设请求 A 已经开始输出，请求 B 此时带着长文档到达。如果 GPU 接下来执行 B 的 Prefill，A 就要等这次计算完成，才能继续下一轮 Decode。

从 A 的角度看，前两个 token 还在正常输出，第三个却迟迟没有出现。这个停顿可以用相邻 token 的时间间隔，也就是 ITL 来观察。TPOT 是整条请求的平均值，可能会把这一次较长的等待平均掉，相关区别见 [Benchmark 入门](https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part1/%E7%AC%AC5%E7%AB%A0_Benchmark%E5%85%A5%E9%97%A8.md)。

![图 19](/images/attention-quant-parallel-pd/img-19.png)

*图 1. B 的 Prefill 插入后，A 的下一轮 Decode 需要等待。下方展示分开调度的过程，时间为示意。*

#### 2.3 Chunked Prefill 的作用与限制

在 Part II 的[连续批处理与调度](https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part2/%E7%AC%AC6%E7%AB%A0_ContinuousBatching%E4%B8%8E%E8%B0%83%E5%BA%A6.md)中，我们介绍过 Chunked Prefill：把 B 的长输入分成几块，每次只处理一部分，让 A 有机会穿插执行 Decode。

这样能缩短 A 的单次等待，但两种工作仍然共用 GPU。块切小了，B 需要更多轮才能处理完输入；块切大了，A 又要等得更久。如果请求持续到达，这种相互影响就会反复出现。

另一个办法是让它们使用不同的 GPU：B 在一组卡上做 Prefill，A 在另一组卡上继续 Decode。这就是 PD 分离的基本思路。

### 3 PD：按推理阶段分工

#### 3.1 P 处理输入，D 继续生成

分离后，负责 Prefill 的一端称为 P，负责 Decode 的一端称为 D。每一端可以是一张 GPU，也可以是一组 GPU。（甚至可以是不同类型的GPU，NPU，etc。只需要做相应适配即可，技术上称之为异构PD分离）

例如，P 收到一份文档后，先计算文档的 KV Cache，再交给 D。D 拿到这些历史状态，就可以接着生成回答，不用重新计算整份文档。P 则可以去处理下一条请求。

两端都要经过模型的全部层，所以各自需要一份完整的模型权重。模型较大时，可以在各自的 GPU 组内使用上一章的 TP、EP 或 PP。PP 划分的是模型层，PD 划分的是输入处理和后续生成这两个阶段。

#### 3.2 一条请求从 P 到 D

从请求进来，Router 为它选好 P 和 D 后，接下来会经历三个步骤：

1. Prefill：P 处理输入，计算各层的 KV，并采样出第一个 token。
2. 传输 KV：D 准备好接收空间，P 将所需 KV、首个 token 和请求信息交给 D。
3. Decode：D 使用收到的 KV 和首个 token，计算出第二个 token，然后逐步生成剩余回答。

> 参考图示：[请求经过 P 与 D 的完整路径（zero-to-sglang）](https://github.com/datawhalechina/zero-to-sglang/raw/main/course-material/ch/part3/images/5-2-%E8%AF%B7%E6%B1%82%E7%BB%8F%E8%BF%87P%E4%B8%8ED.png)

*图 2. P 算好输入的 KV 和首个 token，D 接收后继续生成。两端各自运行完整模型。*

这里搬过去的是输入对应的历史状态。交接完成后，D 每生成一步，就把新的 KV 加到自己的缓存中，后续生成继续在 D 上完成。SGLang 的 [PD 文档](https://docs.sglang.io/docs/advanced_features/pd_disaggregation)和 [Prefill 实现](https://github.com/sgl-project/sglang/blob/0c2e211930c10117beb4c52591bffe237525afdf/python/sglang/srt/disaggregation/prefill.py)介绍了这一过程。

#### 3.3 两端分别调优

现在，B 在 P 上处理长文档，A 在 D 上继续生成，A 不必再等 B 的 Prefill 算完。P 可以集中处理较大的输入 batch，D 则可以根据正在生成的请求数量，控制每轮计算的耗时。

这给两端留下了分别调优的空间。不过，D 接收的请求太多时，输出仍然会变慢。因此，分开以后还需要安排好两端的设备数量，并保证 KV 能及时传过去。

### 4 PD 分离的代价

#### 4.1 KV Cache 的传输时间

原来 Prefill 和 Decode 在同一组卡上，算好的 KV 留在显存里就能继续使用。分开以后，这些数据需要从 P 搬到 D。输入越长，要保存和传输的 KV 通常也越多。

假设一条请求需要传输 1GiB KV，可以用数据量除以有效带宽，粗略估算传输时间：

$$T_{\text{transfer}} \approx \frac{S_{\text{transfer}}}{B_{\text{effective}}}$$

有效带宽为 20GiB/s 时，搬完约需 50ms；降到 5GiB/s，就约需 200ms。在 D 拿到所需 KV 之前，这条请求还不能继续生成后续 token。

> 参考图示：[KV 传输量与带宽关系（zero-to-sglang）](https://github.com/datawhalechina/zero-to-sglang/raw/main/course-material/ch/part3/images/5-3-KV%E4%BC%A0%E8%BE%93%E9%87%8F%E4%B8%8E%E5%B8%A6%E5%AE%BD.png)

*图 3. 同样传输 1GiB KV，有效带宽相差四倍，传输时间也相差四倍。数字为教学假设，未计入排队等开销。*

多条请求同时传输时，还会分享链路带宽。如果 P 很快算完了一批输入，但 KV 来不及搬到 D，请求仍然会堵在中间。所以，PD 分离需要较好的互联，尤其要看多条请求同时传输时，实际能达到多少带宽。

#### 4.2 模型副本与显存占用

除了通信，还要考虑模型副本。P、D 各自保存权重，也都需要显存放 KV 和中间结果。传输过程中，同一份 KV 还可能在两端同时存在；D 接收以后，又要为后续生成留下空间。

如果模型只能勉强放进现有设备，就很难再单独划出一组卡运行另一份模型。PD 分离更适合已有一定部署规模、能够分别给两端分配资源的场景。

#### 4.3 P 和 D 的资源分配

两端不一定要分到相同数量的 GPU。例如，文档问答往往输入长、回答短，P 要处理的工作较多；长文生成则可能输入不长，D 却要连续运行很多轮。前者可以考虑多分一些资源给 P，后者则更需要 D 的容量。

实际调整时，可以看请求在什么地方排队。P 前面排了很长的队，而 D 还有空余，就说明输入处理跟不上。反过来，如果 P 已经算完，D 上却积累了大量正在生成的请求，就需要给 D 更多资源。若请求都在等 KV 传输，则应该先检查网络。

前缀缓存也会影响这个比例。同一份长文档被反复使用时，P 可能只需计算新问题，工作量就比每次重算整篇文档小得多。

### 5 实战与性能评估

#### 5.1 适用场景

可以用三种常见的请求来理解：

| 场景 | 主要问题 | PD 分离能做什么 |
| --- | --- | --- |
| 长文档问答 | 新文档的 Prefill 影响已有回答的输出 | 将输入处理放到 P，让 D 继续生成；需要留意长文档 KV 的传输量 |
| 长回答生成 | 请求长时间留在 Decode，D 越来越忙 | 给 D 分配更多资源，P 使用较少资源处理输入 |
| 少量短问短答 | GPU 原本就没有太多工作 | 分离的收益可能很小，还会增加一次 KV 传输 |

因此，持续有请求进入、两阶段工作量差异明显的服务，更值得尝试 PD 分离。如果请求很少，一边的 GPU 空闲，另一边却在排队，分开反而可能降低设备利用率。

#### 5.2 DeepSeek-V3 性能测试

SGLang 团队在 [2025 年 5 月的大规模部署文章](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/)中报告了 DeepSeek-V3 的以下结果。每个节点有 8 张 H100，节点之间使用 InfiniBand：

| 测试阶段 | 测试配置 | 每节点吞吐 |
| --- | --- | --- |
| Prefill | 4 个节点，EP32，输入长度 2K | 54,543 input token/s |
| Decode | 9 个节点，EP72，输入长度 2K | 22,282 output token/s |

两阶段是分别测试的，测试时假设另一端有足够资源。原文中，Decode 相对 TP16 基线最高提高约 5.2 倍，但这个结果同时使用了 EP、更大的 batch 等优化。因此，它展示的是整套部署方案的收益，不能把全部提升都归给 PD 分离。

#### 5.3 KV Cache 传输优化

前面用“数据量除以带宽”估算过传输时间。要减少这部分等待，可以从三个方向入手：

- 量化优化，少传一些。 在两端都支持的情况下，使用更低精度的 KV，减少每个元素占用的字节数。精度影响与后端要求可参见 [KV Cache 量化文档](https://docs.sglang.io/docs/advanced_features/quantized_kv_cache)。
- 增加传输带宽。 使用适合设备拓扑的传输方式，例如 RDMA，减少不必要的中转。
- 重叠计算与传输。 P 算好一部分 KV 后就先发送，继续计算后面的部分，让传输与计算重叠。这样可以减少最后集中搬运的等待，相关支持见 [PD 文档](https://docs.sglang.io/docs/advanced_features/pd_disaggregation)。

> 参考图示：[前缀复用与 KV 传输协同（zero-to-sglang）](https://github.com/datawhalechina/zero-to-sglang/raw/main/course-material/ch/part3/images/5-4-%E5%89%8D%E7%BC%80%E5%A4%8D%E7%94%A8%E4%B8%8EKV%E4%BC%A0%E8%BE%93.png)

*图 4. P 命中缓存可以少算；D 也有可复用前缀、且传输过程支持时，才能进一步少传。*

这也解释了 PD 分离与[分层缓存](https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part3/%E7%AC%AC3%E7%AB%A0_%E5%88%86%E5%B1%82%E7%BC%93%E5%AD%98.md)为什么可以配合。假设 P 已经保存了文档的 KV，第二次提问时可以直接复用。如果 D 没有这份缓存，P 机器可以把它传过去；或者如果 D 也保留了同样的前缀，而且传输过程支持复用，就可以只发送缺失部分。HiCache 让 P 有机会保留、恢复更多文档前缀，减少重复 Prefill；D 则专门负责后续生成。
