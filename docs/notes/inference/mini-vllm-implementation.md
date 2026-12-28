---
title: "Mini-vLLM 源码与核心组件笔记：Linear、FlashAttention/Triton、PagedAttention 与 KV Cache"
date: 2026-11-19
summary: "结合手写与源码拆解，系统梳理推理引擎底层核心模块：TP Linear、Embedding、FlashAttention（含 Triton 实现）、PagedAttention、KV Cache 与 RoPE。"
tags:
  - "Mini-vLLM"
  - "FlashAttention"
  - "Triton"
  - "PagedAttention"
  - "KV Cache"
featured: false
order: 6
---
# Mini-vLLM 源码与核心组件笔记：Linear、FlashAttention/Triton、PagedAttention 与 KV Cache

## Linear

#### tp_size, world_size, shard_size是什么

这份笔记以 vLLM 官方实现为准。先记住：**GPU 数量描述硬件，`world_size` 描述通信组人数，`tp_size` 描述一起分担张量计算的人数。** 官方通过独立的 TP 通信组管理张量并行。([docs.vllm.ai](https://docs.vllm.ai/en/stable/api/vllm/distributed/index.html))


**1．进程数量和进程编号**


`world_size` 必须结合“哪个通信组”理解；`rank` 也必须结合所属组理解。vLLM 的 TP 查询函数返回的是 TP 组的大小和组内编号。([docs.vllm.ai](https://docs.vllm.ai/en/stable/api/vllm/distributed/index.html))


| 名称 | 含义 |
|-|-|
| 全局 `world_size` | 全局通信组中的进程数 |
| 全局 `rank` | 当前进程在全局组中的编号 |
| `tp_size` | 当前 TP 组中的进程数 |
| `tp_rank` | 当前进程在 TP 组内的编号，从 `0` 开始 |


官方查询 TP 信息的接口是：


```Python
get_tensor_model_parallel_world_size()
get_tensor_model_parallel_rank()
```


它们分别读取：


```Python
get_tp_group().world_size
get_tp_group().rank_in_group
```


所以 **`tp_size` 不一定等于全局 `world_size`**。([docs.vllm.ai](https://docs.vllm.ai/en/stable/api/vllm/distributed/index.html))


**基本对，但严格来说，`world_size` 数的是当前通信组内的进程数，不是 GPU 数量。**


在我们一直讨论的“一进程对应一张 GPU”配置下，这两个数量相等：


```Plain Text
通信组里有 4 个进程
每个进程使用不同的一张 GPU
→ 这个组用了 4 张 GPU
→ world_size = 4
```


还要看你查询的是哪个组：


```Python
dist.get_world_size()          # 默认全局通信组的进程数
dist.get_world_size(group=组)  # 指定通信组的进程数
```


所以，全局用了 8 张 GPU、每个 TP 组用了 2 张时：


```Plain Text
全局组的 world_size = 8
TP 组的 world_size  = 2，也就是 tp_size
```


**记成“组里有多少个进程一起通信”最准确；在一进程一卡时，就可以理解为“这个组用了几张卡”。**


**2．本机 GPU 数量与 TP 的关系**


在通常每个 GPU 对应一个计算进程的部署中，`tensor_parallel_size=2` 表示用两个 GPU 分担张量计算。机器拥有多少张卡，并不会自动决定 TP 配置；TP 也可以跨机器。([docs.vllm.ai](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/))


下面是只考虑 TP、PP 的配置示例；PP 表示把模型的层分到不同流水线阶段。([docs.vllm.ai](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/))


| 配置 | 参与计算的 GPU 数量 | 含义 |
|-|-|-|
| TP=2，PP=1 | 2 | 每层由两个进程协作 |
| TP=4，PP=1 | 4 | 每层由四个进程协作 |
| TP=2，PP=2 | 4 | 两个流水线阶段，每阶段两个进程协作 |


在这个限定范围内：


```Plain Text
参与模型计算的进程数 = TP × PP
```


不能在引入其他并行方式后，无条件套用这个公式。([docs.vllm.ai](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/))


**3．为什么全局 rank 和 TP rank 不一样？**


官方源码举过一个例子：8 张 GPU，`TP=2`、`PP=4`，TP 组分别为 `[0,1]`、`[2,3]`、`[4,5]`、`[6,7]`。([docs.vllm.ai](https://docs.vllm.ai/en/stable/api/vllm/distributed/parallel_state/))


```Plain Text
全局 rank：   0  1     2  3     4  5     6  7
TP 分组：    [0, 1]   [2, 3]   [4, 5]   [6, 7]
TP rank：     0  1     0  1     0  1     0  1
```


据此，global rank 为 `5` 的进程，其 `tp_rank=1`、`tp_size=2`。切本层权重时使用 TP 组内信息，因此通常切成 **2 份**，而非按全局进程数切成 8 份。([docs.vllm.ai](https://docs.vllm.ai/en/stable/api/vllm/distributed/parallel_state/))


**4．线性层里的 size：数的是特征**


官方区分完整层维度和本地分区维度。`per_partition` 表示当前分区的大小。以下讨论普通、未量化的线性层。([docs.vllm.ai](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/linear/))


| 名称 | 含义 |
|-|-|
| `input_size` | 完整层的输入特征数 |
| `output_size` | 完整层的输出特征数 |
| `input_size_per_partition` | 本地权重对应的输入特征数 |
| `output_size_per_partition` | 本地权重对应的输出特征数 |
| `shard_size` | 某次切片在被切维度上的长度 |
| `output_sizes` | 合并层中，各子投影的完整输出大小 |


**`tp_size` 回答“分几份”，`shard_size` 回答“每份多长”。** 普通均匀分片时：


```Python
shard_size = 被切维度的完整大小 // tp_size
start_index = tp_rank * shard_size
```


这里要求相应维度能被均匀划分。([docs.vllm.ai](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/linear/))


**5．Row 和 Column 到底切哪里？**


官方按 `Y = XA + b` 命名；普通权重存储为 `W=[out, in]`，因此 `A=W.T`。**名字中的行、列对应 A。**([docs.vllm.ai](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/linear/))


以 `input_size=6`、`output_size=4`、`TP=2` 为例，按官方规则推导：


| 层 | 分担什么 | 存储权重 W 的切法 | 本地 W 形状 |
|-|-|-|-|
| `ColumnParallelLinear` | 输出特征 | 切第 0 维，即行 | `[2, 6]` |
| `RowParallelLinear` | 输入特征 | 切第 1 维，即列 | `[4, 3]` |


Column 的本地输入仍有 6 个特征；Row 的本地权重只对应 3 个输入特征。([docs.vllm.ai](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/linear/))


**6．“多个投影”不等于“多张 GPU”**


例如：


```Python
output_sizes = [6, 6]
tp_size = 2
```


按合并列并行的规则，两个投影各输出 6 个特征，每个进程分别保存各投影的 3 个输出对应的权重。`output_sizes` 的列表长度描述投影数量，`tp_size` 描述并行进程数。([docs.vllm.ai](https://docs.vllm.ai/en/latest/api/vllm/lora/layers/column_parallel_linear/))


```Plain Text
进程 0：[A 的前 3 行，B 的前 3 行]
进程 1：[A 的后 3 行，B 的后 3 行]
```


不要把“TP=几，就把所有参数无条件等分几份”当成通用规则。例如官方 QKV 层在 KV 头少于 TP 进程数时，会复制 KV 头。([docs.vllm.ai](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/linear/))


#### 权重矩阵维度问题

nn.functional.linear(x, self.weight, bias = None)

权重维度一般我们设置初始化都是 W =（input_dim, output_dim)

但是实际打印 W的权重矩阵，会发现内部摆放是 （output-dim, input-dim)

这是因为在nn.functional.linear(x, self.weight, bias = None)这个线性层的torch实现内

数学公式：Y = X @ A        + b

代码计算：Y = X @ weight.T + b

真正用于计算的是转置矩阵，所以内部存放是反过来的，但是不影响外部显示调用


#### tp并行中，行并行和列并行到底是怎么切分

和vllm一样，都是继承自LinearBase

两种tp分为行并行和列并行

ColumnParallelLinear  和  RowParallelLinear

官方 vLLM 也这么命名，核心切分设计也是这样。 我查了官方源码说明：它从 Y = XA + b 出发命名，ColumnParallelLinear 切 A 的列，RowParallelLinear 切 A 的行。(docs.vllm.ai)

这里的A是原来转置后的矩阵，**也就是行按照输入维度切分，列按照输出维度切分**


绕的原因在于：**官方说明里的 A，对应代码实现中的 `weight.T`**。对照代码即为：


数学公式：Y = X @ A        + b

代码计算：Y = X @ weight.T + b


所以：A = weight.T


形式化理解的话，一个是从输入维度切分权重，一个是从输出维度切分权重

RowParallelLinear     # 分输入

ColumnParallelLinear  # 分输出


### 其他并行策略

| 并行策略 | 大模型推理中的优缺点 |
| --- | --- |
| 数据并行 (DP) | 优点：处理多请求的基础且常用策略，实现简单。<br>缺点：内存冗余，每个设备需保存完整模型副本。PD 分离架构下，其角色常转化为请求级调度。 |
| 张量并行 (TP) | 优点：最常用于解决单层参数过大问题，能将大层（如 FFN）拆分到多卡。<br>缺点：设备间通信密集，延迟敏感，对设备间互联带宽要求极高。 |
| 流水线并行 (PP) | 优点：可拆分极深模型（层数多）。<br>缺点：推理中不常用。因天然存在串行依赖，会引入“气泡”，极大降低推理效率和增加延迟。 |
| 序列并行 (SP) | 优点：较常用于处理长序列，可拆分激活内存和注意力计算，是 TP 的有效补充。<br>缺点：同样引入额外通信，实现复杂度较高。其思想与 CP（上下文并行）类似。 |
| 专家并行 (EP) | 优点：MoE 模型专用的高效扩容方式，仅激活部分参数，扩展性好。<br>缺点：仅限于 MoE 架构，需要复杂的负载均衡与路由。 |
| 上下文并行 (CP) | 优点：一种更细粒度的 SP，专注于优化 KV Cache 在长上下文中的内存分布。<br>缺点：通常不作为独立策略，而是被融入 SP 的优化中。 |

实际选用时，需结合具体场景综合考虑，例如模型参数量、PD/AF分离需求、硬件拓扑特点等因素([6])([7])。


## Embedding

#### Embedding 与 LM Head 笔记


- **Embedding**：`token ID → 向量`。权重形状为 `[词表大小, hidden_size]`，张量并行按词表切分；各卡查本地 token，mask 掉不属于本卡的结果，再求和。
- **LM Head**：`隐藏向量 → 每个 token 的分数（logits）`。本项目每卡计算本地词表分数，拼接后裁掉补齐部分。
- **Prefill**：本项目通过 `cu_seqlens_q[1:] - 1` 取每条序列最后一个位置，再计算 logits。
- **共享权重**：Embedding 用权重行表示 token；LM Head 用同一行与隐藏向量做点积。共享是参数绑定，不是 tokenizer 和 detokenizer 互逆。
- **对照 vLLM**：核心思路相同，都是按词表切分并补齐；vLLM 还支持量化、LoRA 额外词表和融合 embedding 等路径。当前 vLLM 的 `ParallelLMHead.forward` 不直接计算 logits，而是将权重用于 sampler 路径；权重共享通过 `tie_weights` 接口处理。([github.com](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/vocab_parallel_embedding.py))

```Plain Text
文本 → Tokenizer → token ID → Embedding → 模型 → hidden state
    → LM Head/logits → 采样 token ID → Detokenizer → 文本
```


`cu_seqlens`  
用于表示多个seq拼接后的边界

例如[0, 22, 54, 88]

那就是这里是3个seq拼接而成，具体长度是  0-21， 22-53， 54-87


`cu_seqlens` 表示累积序列长度（Cumulative Sequence Lengths），用于定位多个序列打包后的边界。对于 $B$ 条序列，它有 $B+1$ 个元素；相邻两个值表示一条序列的左闭右开区间。FlashAttention 使用这一约定索引打包后的数据。


## Attention

### FlashAttention

gpu中有HBM（很大，就是gpu层面的内存，一般几十GB，读写速率1.x TB/s）和SRAM（1x.x TB/s很小大约几十KB，当做cpu中的寄存器，多级缓存）

FlashAtten具体原理就是将传统atten的整个q头和kv头做的运算进行分块拆分，

**普通矩阵乘法本身也会分块。** FlashAttention 的关键是把打分、Softmax 和乘 V 的计算融合，让中间结果尽量留在片上，避免完整的 $N\times N$ 矩阵在 HBM 中反复读写。


#### 主要就是两个循环

外循环循环q block，然后针对qhead分的每一个q block进行内循环，就是对每一个分块的kv block进行分数计算

具体通过 `BLOCK_M` 代表 q block 大小，`BLOCK_N` 控制 kv 块大小。


#### **关键机制是Online Softmax** 


具体普通softmax相当于要整体计算所有token，这里online就是进行了分块softmax，就会造成我们安全softmax中分子分母指数上同时减去最大值那里计算的最大值不一样，因此每块计算时保留当前块最大值，然后到下一块计算时比较当前块最大值和历史块最大值，用最大值来处理当前块，然后用最大值之间差值来缩放（就是对原来结果乘以一个e^(原来最大-现在最大)的系数）原来前面块的计算，这样保证到当前块时，所有结果都是用同一个最大值进行的安全softmax


每一行的归一化分母跨越所有 K 块(公式中最后分母的根号dk），因此不能“各块分别 Softmax，再直接相加”。它会持续**维护行最大值、指数和及加权输出，并在最大值变化时重新缩放已有结果**。代码中scale参数

例如两个块各只有一个分数 $0$、$0$，各自 Softmax 都是 $1$，但合起来的正确权重是 $0.5,0.5$。


Online softmax 用于分块计算 attention：**不保存完整的 attention 分数矩阵，而是逐块维护最大值、分母和加权分子，最后统一归一化。**

普通 attention 为：

$$s_j=\frac{q_i k_j^\top}{\sqrt{d_k} },\qquad o_i=\frac{\sum_j e^{s_j-m}v_j}{\sum_j e^{s_j-m} }, \qquad m=\max_j s_j$$

下面只考虑一个 query 行；不同 query 行分别维护自己的状态。

**每处理完一块，保留三个累积量：**

| 变量 | 含义 |
|-|-|
| `m_i` | 所有已处理分数的最大值 |
| `l_i` | 分母：$\sum_j e^{s_j-m_i}$ |
| `acc` | 加权分子：$\sum_j e^{s_j-m_i}v_j$，是一个向量 |

`acc` 和 `l_i` 都是历史块**合并后的结果**，无需分别保存每一块。

**新块到来时，更新共同最大值并校正历史结果：**

$$m_{\text{新} }=\max(m_{\text{旧} },\max s_{\text{当前块} })$$

$$\alpha=e^{m_{\text{旧} }-m_{\text{新} } },\qquad p_j=e^{s_j-m_{\text{新} } }$$

然后更新：

$$acc_{\text{新} }=\alpha\,acc_{\text{旧} }+\sum_{j\in\text{当前块} }p_jv_j$$

$$l_{\text{新} }=\alpha\,l_{\text{旧} }+\sum_{j\in\text{当前块} }p_j$$

缩放成立的原因是：

$$e^{s_j-m_{\text{旧} } }\cdot e^{m_{\text{旧} }-m_{\text{新} } } =e^{s_j-m_{\text{新} } }$$

因此，乘一个公共系数就能把全部历史结果换算到新最大值下，无需重新读取历史分数。若最大值没有变化，`alpha = 1`。

对应代码为：

```Python
# qk 已经乘过 1 / sqrt(d_k)
m_new = tl.maximum(m_i, tl.max(qk, axis=1))
alpha = tl.exp(m_i - m_new)
p = tl.exp(qk - m_new[:, None])

acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
l_i = l_i * alpha + tl.sum(p, axis=1)
m_i = m_new

# 所有 KV 块处理完后
output = acc / l_i[:, None]
```

需要记住的区别：

- `p` 只是指数权重，**尚未归一化**；每块并没有独立完成一次 softmax。
- $1/\sqrt{d_k}$ 在计算指数**之前**缩放 QK 分数；最终除的是 **`l_i`**。
- 算法在数学上等价于整体 softmax；实际浮点运算可能因计算顺序和精度产生误差。

vLLM 的 Triton 后端采用同样的更新逻辑：`vllm/v1/attention/ops/triton_attention_helpers.py` 中的 `softmax_step` 负责更新最大值与分母，调用方缩放并累加 `acc`，同时支持各分段并行计算后再按各段最大值缩放合并。

| 维度 | 显式构造注意力矩阵 | FlashAttention |
| --- | --- | --- |
| 原理 | 分步计算并保存完整打分/概率矩阵 | 分块融合计算，增量更新输出 |
| 优点 | 直观，方便检查注意力权重 | 减少显存占用和数据搬运 |
| 限制 | 长序列中间矩阵很大 | 实现复杂，不直接提供完整权重矩阵 |
| 稠密计算复杂度 | $O(N^2 d)$ | 仍为 $O(N^2 d)$ |
| 注意力中间存储 | $O(N^2)$ | 无需保存完整二次方矩阵 |


~~根据其中最大的（一般是q头，因为gqa等一般多个q头对应一个kvhead）来决定分块大小，然后用分块的方式来直接在SRAM中做atten来进行加速，因为直接做普通不分块SRAM放不下~~

这里表述分块机制错误，“块大小决定一个任务一次算多少 token，grid 决定这些任务怎么分工；这份教程按 Q 块、Q 头、序列分工，但实际 vLLM 不只有这一种划分。”

先分清两件事：**每个任务做多大，以及一共分配多少任务。**

`BM` 表示一个任务负责多少个 Q token，`BN` 表示它每次处理多少个 KV token。块不是越大越好，还要考虑片上存储和执行效率，所以这些大小需要结合硬件、头维度等条件选择。([triton-lang.org](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html))

按下方示意图，先固定一条序列和一个 Q 头，再沿 token 方向切块。假设每块 32 个 token，最长序列有 70 个 token，就需要 3 块；有 16 个 Q 头、2 条序列，因此 `grid=(3,16,2)`。

**grid 里的一个格子，就是一个任务：负责某条序列、某个 Q 头、某一段 token 的输出。** 比如 `(1,0,0)`，就是第一条序列、第一个 Q 头、下标 `[32,64)` 这段 token。

这个任务拿着自己的 Q 块，分批读取需要参与注意力计算的 KV，最后得到自己的输出。**不是第二块 Q 只和第二块 KV 做注意力。** 这种“固定 Q 块、循环处理 KV 块”的方式也能在官方 Triton 示例中看到。([triton-lang.org](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html))


**因此grid是任务划分，不是切分运算或者存储单元**

![图 1](/images/mini-vllm-implementation/img-1.png)


因此涉及到一系列的内存访问设计，比如这里分块后必然会出现有的块装满，装不满，完全没装，需要进行定位与跳过


  

### Triton进行FlashAtten实现

Triton 用 grid 划分计算任务，每个格子对应一个程序实例（Program Instance）；程序实例通过自己的坐标，确定要处理哪部分数据。

![图 2](/images/mini-vllm-implementation/img-2.png)

这里grid【a, b, c] 分别代表每一组的a个块，b个head，c个sequence


比如这里加入我们有两个序列，长度是70和34，合起来就是上面qkv中标注的104个token

每个token对应就是16个q头，和使用gqa变成的对应的8个kvhead，


**该实例拿着这块 Q，循环处理需要参与计算的 K/V 块，最后得到这块 Q 的输出。** 不能理解为“第 1 块 Q 只和第 1 块 K/V 计算”；官方 Triton 前向示例就是**固定 Q 块、在内部遍历 KV 块**


#### grid划分

其实就是把原本要计算的16个q头，每个头70个token embeddings，总共两个seq，通过triton的grid进行切分，对每个seq内的token维度进行32个一块的切分分块，其余保持不动，

更准确地说，这份 mini-vLLM 把 Q 的 token 维按 32 个一块切分，同时用另外两个 grid 维度标记 Q 头和序列。


假设两条序列长度为 70、34，Q 有 16 个头，每个头维度为 128，Q 块大小为 32：

```Plain Text
grid = (ceil(70 / 32), 16, 2)
     = (3, 16, 2)
       Q块数  Q头数 序列数
```

也就是：**每条序列按自己的 token 维切块；每个 Q 头、每条序列分别有对应的计算任务。** Triton 的 `program_id` 读取的是当前任务在各个 grid 轴上的编号。【([triton-lang.org](https://triton-lang.org/main/python-api/generated/triton.language.program_id.html))】


具体切分主要通过两个参数BLOCK_M 和BLOCK_N

```Python
BLOCK_M = 32
BLOCK_N = 16
head_dim = 128

一个 grid 任务：
    固定 Q 块：32 个 token，每个 128 维
           |
           ├─ 读取第 1 批 KV：16 个 token
           ├─ 读取第 2 批 KV：16 个 token
           └─ ……继续处理所需 KV
           |
    写出这 32 个 Q token 的输出
```


这对应官方示例中：Q 块形状为 `[BLOCK_M, HEAD_DIM]`，K/V 块为 `[BLOCK_N, HEAD_DIM]`，内部循环按 `BLOCK_N` 前进。([triton-lang.org](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html))

| 概念 | 直观理解 | 在当前实现中的作用 |
| --- | --- | --- |
| `BLOCK_M` | 一个任务负责多少个 Q token | 决定 Q 需要分成多少个任务块 |
| `BLOCK_N` | 一个任务每次处理多少个 KV token | 决定内部遍历 KV 的步长 |
| `grid` | 总共启动多少任务、怎样编号 | 对应图中为 `(Q 块数, Q 头数, 序列数)` |

按上述映射，如果最长序列为 70：

```Python
max_len, q_heads, sequences = 70, 16, 2
BLOCK_M, BLOCK_N = 32, 16

grid = ((max_len + BLOCK_M - 1) // BLOCK_M, q_heads, sequences)
print(grid)  # (3, 16, 2)；这个公式没有使用 BLOCK_N
```


总结就是：

`BLOCK_M` 决定 Q 怎么切、一个任务负责多少输出；`BLOCK_N` 决定任务内部每次拿多少 KV 来计算。在这份实现里，改变 `BLOCK_M` 会改变 grid 的 Q 块数量，改变 `BLOCK_N` 则不直接改变 grid。GQA 的头数比例用于确定 Q 头对应哪个 KV 头，不要求两个块大小保持同样比例。


#### **grid 里每一块代表什么**

一个坐标就是一个任务。例如 `(1, 15, 0)` 表示：

> 第 0 条序列、第 15 个 Q 头、Q token 的第 1 块，也就是局部下标 `[32,64)`。

这个任务处理的是 **32 个 token 各自的 128 维 Q 向量**，并写出对应的 32 个输出向量。长度为 34 的序列，第二块只有 2 个有效 token，第三块没有有效 token。

“其余保持不动”可以理解为：**这个任务固定了序列和 Q 头，只切 Q 的 token 范围。** 但 KV 不是完全不动或只取同编号的一块；任务还会按实现设定的 KV 块大小，读取对应序列的 K/V 块来完成注意力计算（参考 [Triton Fused Attention 教程](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)）。

#### 和真实 vLLM 的区别

上述映射仅对应这份 mini-vLLM 实现，不能直接当成真实 vLLM 的固定规则。例如，当前 vLLM `main` 分支的 Triton attention 后端中，源码注释给出的一个二维 kernel grid 是 `(num_q_blocks, num_heads_kv)`，并且在特定条件下会选择三维 kernel。


### PagedAttention

![图 3](/images/mini-vllm-implementation/img-3.png)

![图 4](/images/mini-vllm-implementation/img-4.png)

Kv cache 这个 [2,28,73,256,8,128] 代表的具体含义就是

2：kcache和v cache

28：代表模型的28个layer，每个layer维护一个各自的kvcache

73：每个layer中的kv各自维护73个块

256：每个块中有256个kcache

8：每个kcache中存放8个head

128：每个head中有128dim长

![图 5](/images/mini-vllm-implementation/img-5.png)

真实存储中只维护一个block table，逻辑地址计算得到，所以主要就是table指针，k块指针，v块指针

先算出逻辑偏移量，然后在table中找到物理起始地址，再加上偏移量获取真实kv缓存

![图 6](/images/mini-vllm-implementation/img-6.png)

需要注意一个命名上的区别：**这行算的是 `max_chunks`——最多循环几轮，不是 chunk 的大小。chunk 的大小已经由 `BLOCK_N` 指定了。**


```Python
max_chunks = tl.cdiv(max_num_blocks * block_size, BLOCK_N)
```


它就是：

$$\text{最多几轮}=\left\lceil\frac{\text{块表最多能覆盖的 token 数} }{\text{每轮处理的 token 数} }\right\rceil$$


我们用一个具体例子拆开。


**① 存储：每个缓存块能放 16 个 token**


```Python
block_size = 16
max_num_blocks = 10  # 当前块表每行有 10 个块编号位置
```


所以这张表的一行最多能指向：


```Plain Text
10 个缓存块 × 每块 16 个 token = 160 个 token 的容量
```


注意，`max_num_blocks` 是表的宽度，并不表示每条 seq 都实际用了 160 个 token。


**② 计算：作者决定每轮处理 64 个 KV token**


```Python
BLOCK_N = 64
```


这个 `64` 是 **kernel 的计算配置**，并不是由 `block_size` 推导出来的。


在这份 decode 实现中，它表示：**固定当前的 q，每轮与对应 KV head 中的最多 64 个 token 计算 attention。**


**③ 因此，最多需要 3 轮**


```Python
max_chunks = tl.cdiv(160, 64)
           = 3
```


`tl.cdiv` 是向上取整的除法：


```Plain Text
第 0 轮：token   0～63
第 1 轮：token  64～127
第 2 轮：token 128～159   ← 容量范围内剩余 32 个
```


如果当前 seq 实际只有 70 个 token：


```Plain Text
第 0 轮：处理 token 0～63
第 1 轮：只处理 token 64～69
第 2 轮：跳过
```


这是由后面的 `context_len` 判断控制的。


---


虽然 `BLOCK_N` 沿用了 FlashAttention 中“控制每个 KV 块 token 数”的命名，但**这里的“块”应理解为计算块（tile），而不是物理缓存块（block）：**


```Plain Text
block_size：存储时，一页装几个 token
BLOCK_N：  计算时，一轮处理几个 token
max_chunks：覆盖这些页的容量，最多要算几轮
```


在上面的例子中，**一次计算 chunk 覆盖 4 个缓存块**：


```Plain Text
一个 chunk：64 个 token
             │
             ├─ 缓存块 0：16 个 token
             ├─ 缓存块 1：16 个 token
             ├─ 缓存块 2：16 个 token
             └─ 缓存块 3：16 个 token
```


**存的时候按 16 个一页组织，算的时候按 64 个一批处理；两种划分服务于不同目的。**

![图 7](/images/mini-vllm-implementation/img-7.png)


## KV cache

具体用triton实现，注意参数slot-mapping

其余几个ptr都是指针

![图 8](/images/mini-vllm-implementation/img-8.png)

slot-mapping其实指的是下图中在schduler为经过分词器编程token号后判断当前seq需要几个block分配，然后由slot-mapping来记录其在块内的具体地址，由block-table记录该seq分配的块号，每个seq开头分配不同块，空余处用于decode时填充

![图 9](/images/mini-vllm-implementation/img-9.png)


#### 具体使用triton内核

这里的 **program 可理解为“GPU 上执行这份 kernel 代码的一个任务实例”**。编写一份 kernel，启动时可调度大量实例并行执行、各自处理不同的数据分片（参考 [Triton 官方教程](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)）。


用普通函数类比会更直观。假设有一个函数：


```Python
def store_one(token_idx, head_idx, key, value, ...):
    # 只处理指定 token、指定 head 的 KV
    ...
```


如果有 3 个 token、2 个 head，传统串行写法为：


```Python
for token_idx in range(3):
    for head_idx in range(2):
        store_one(token_idx, head_idx, key, value, ...)
```


这里有 **一份函数代码、六次执行任务**。


在 Triton 代码中：


```Python
grid = (3, 2)
store_kvcache_kernel[grid](key, value, ...)
```


同样指定了六个任务实例，每一个就叫一个 **program instance**，通常简称 **program**。这些任务由 GPU 并行执行；上面的 Python 循环仅用于类比任务划分，实际并非在 Python 侧逐个调用。


核心区别在于，无需将 `token_idx` 和 `head_idx` 显式作为参数传入，而是在 kernel 内通过 `program_id` 查询**当前任务自身的坐标**（参考 [triton.language.program_id](https://triton-lang.org/main/python-api/generated/triton.language.program_id.html)）：


```Python
@triton.jit
def store_kvcache_kernel(...):
    token_idx = tl.program_id(0)
    head_idx  = tl.program_id(1)
    ...
```


对于这个例子，任务分工如下：


| program 坐标 | 内部 `token_idx` | 内部 `head_idx` | 负责处理的数据 |
|-|-|-|-|
| `(0, 0)` | 0 | 0 | `key[0, 0, :]` 和对应的 V |
| `(0, 1)` | 0 | 1 | `key[0, 1, :]` 和对应的 V |
| `(1, 0)` | 1 | 0 | `key[1, 0, :]` 和对应的 V |
| `(1, 1)` | 1 | 1 | `key[1, 1, :]` 和对应的 V |
| `(2, 0)` | 2 | 0 | `key[2, 0, :]` 和对应的 V |
| `(2, 1)` | 2 | 1 | `key[2, 1, :]` 和对应的 V |


这里 **`program_id(0)` 的 `0` 表示“查询第 0 个坐标轴”，不是“获取第 0 个 program”**。同一行代码在不同 program 中执行，便会得到各自的坐标。


## Profiling 方法与实验设计

对自研 Mini-vLLM 引擎做性能剖析，推荐工具链进阶顺序为：**PyTorch Profiler → Nsight Systems → Nsight Compute**（先算子级与时间线定位，锁定具体慢 kernel 后再下钻硬件计数器）。最有效的方式是带着具体问题去采集数据，例如：“上下文变长后，decode 延迟为什么上升？”

标准工程闭环遵循：**确定测试场景 → 确认结果正确 → 测量基线 → Profiling 定位瓶颈 → 单因素修改 → 复测验证**。

### 核心工具与学习参考

| 顺序 | 参考资料 | 核心用途 |
|-|-|-|
| 1 | [PyTorch Profiler 官方入门](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) | 统计算子耗时、添加阶段标记、导出时间线 |
| 2 | [Nsight Systems 官方指南](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) | 查看 CPU/GPU 协作、kernel 空隙、拷贝与同步 |
| 3 | [Triton Fused Softmax 教程](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html) | 建立 kernel 微基准、正确性校验与不同 shape 对比 |
| 4 | [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) | 分析单个 kernel 的计算与访存硬件利用率 |

实操中先落地前两项即可覆盖绝大多数瓶颈定位：

- **PyTorch Profiler 四项核心操作**：用 `profile(...)` 记录 CPU/CUDA 活动、用 `record_function(...)` 标注 `prefill` / `decode` 阶段、用 `key_averages()` 聚合算子耗时、用 `export_chrome_trace(...)` 导出 Chrome Trace 查看算子与 GPU kernel 对应关系，确保能在 decode trace 中准确指认 attention、GEMM 与 KV 写入。
- **Nsight Systems 聚焦诊断**：重点关注“Focused Profiling”与“PyTorch Profiling”，回答三个问题——GPU 是否持续满载？气泡前 CPU 在做什么？是否存在频繁 H2D/D2H 拷贝或显式同步？

### 实验场景与基线设计

> 单卡、固定模型与 dtype，系统测量 batch size 与上下文长度对 decode 延迟的影响。

| 变量 | 实验取值 |
|-|-|
| decode batch size | `1、4、16` |
| 上下文长度 | `128、512、2048` |
| 端到端输出长度 | 固定 `128 tokens` |
| 初始功能配置 | 暂关前缀缓存，明确记录 CUDA Graph 开关状态 |
| 记录指标 | 每步 decode 耗时、总输出 tokens/s、主要 kernel 耗时 |

离线引擎阶段先聚焦 prefill / decode 阶段耗时；扩展至在线服务后再纳入 TTFT、TPOT 与端到端请求延迟（注意服务端 TTFT 包含排队等待，不能直接等同于 prefill kernel 耗时，参考 [vLLM Benchmarking CLI](https://github.com/vllm-project/vllm/blob/main/docs/benchmarking/cli.md)）。

### 待验证的瓶颈假设与证据链

在 Mini-vLLM 的 `layers/attention.py` 实现中，PagedAttention 内核在每个 chunk 内通过循环逐个位置加载 K 和 V，由此提出待测假设：

> 随着上下文长度增长，该段 attention 是否成为 decode 主瓶颈？能否通过重构数据加载与计算分块方式降低耗时？

验证证据链如下：

```Plain Text
测量不同上下文长度的 decode 耗时
                ↓
查看 attention 占了多少时间
                ↓
单独提取 attention，建立正确性测试和微基准
                ↓
修改内核，比较不同形状的表现
                ↓
回到完整引擎验证端到端收益
```

同时须先修复前缀缓存读取与块引用计数边界问题，确保基准测试建立在 100% 正确的输出路径上——错误结果上的加速不具任何工程意义。

### 性能测量三项原则

1. **预热后再测稳定态**：将模型加载、Triton 首次编译、CUDA Graph 捕获与稳定推理严格拆分，显式区分 warmup 与采集窗口；
2. **GPU 计时必须考虑异步执行**：避免直接用 Python 侧时间戳相减当作 kernel 耗时；GPU 算子用 CUDA Events，端到端墙钟时间须在边界完成同步（参考 [PyTorch CUDA Semantics](https://docs.pytorch.org/docs/stable/notes/cuda)）；
3. **归因与测速分离**：Profiler 本身引入观测开销，用于归因分析；最终汇报的性能数字一律在关闭 Profiler 的纯净基准下采集。

阶段性里程碑以 **「可复现基线 + 可解释时间线 + 有证据支撑的瓶颈假设」** 为起点，再围绕核心瓶颈完成端到端闭环优化与正确性回归。
