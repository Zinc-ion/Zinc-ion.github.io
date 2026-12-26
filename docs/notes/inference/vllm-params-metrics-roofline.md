---
title: "vLLM 常用参数、性能指标体系与 Roofline 算术强度分析"
date: 2026-12-16
summary: "系统梳理 vLLM 启动参数分组、TTFT/TPOT/ITL 与分位延迟判读方法，以及 Roofline 模型与核心算术强度推导。"
tags:
  - "vLLM"
  - "Roofline"
  - "性能指标"
  - "推理基础"
featured: false
order: 3
---
# vLLM 常用参数、性能指标体系与 Roofline 算术强度分析

## 常见vllm启动参数

看 `vllm serve` 命令时，最值得先分清三个参数：**`--max-model-len` 管一条序列总共能有多长，`--max-num-batched-tokens` 管整个批一步最多算多少个新 token，`--max-num-seqs` 管一步最多处理多少条序列。** 这三个上限可以同时生效，单位和作用范围各不相同。[vLLM 官方引擎参数](https://docs.vllm.ai/en/stable/configuration/engine_args/)

### 请求长度与调度


> *(原飞书内嵌表格略)*


这里的 **2048、256 和默认开启**来自天数卡 MiniCPM5-2B 实测启动日志；换版本、设备或运行方式时，应以对应实例的启动日志为准。

拿 16k 长上下文场景举例：压测配置的**并发 64**是客户端最多并发发起的请求数。假设一步里有 63 条普通 Decode 请求（每条处理 1 个新 token），另有 1 条长 prompt 正在 Prefill；如果 KV 空间充足，这条 prompt 当步最多可处理 `2048 − 63 = 1985` 个 token。于是同一迭代步里共有 **64 条序列、2048 个新 token 位置**；若 64 条全在普通 Decode，当步只处理 **64 个新位置**。这就是讨论 vLLM 的“batch size”时必须交代单位的原因（详见 [天数 BI-V150 推理优化全记录](/notes/profiling/flagos-minicpm5-deep-dive)）。

### 模型加载与服务入口

参数的通用定义见 [vLLM CLI 文档](https://docs.vllm.ai/en/stable/cli/serve/)，天数插件入口和模型精度配置见 [天数 BI-V150 推理优化全记录](/notes/profiling/flagos-minicpm5-deep-dive)。

### 显存与 KV Cache

工程排障中常遇到：“显存还有空闲，为什么请求仍在排队？”此时需同时排查**当步 token 预算**与 **KV 块是否充足**（参考 [vLLM 缓存参数](https://docs.vllm.ai/en/stable/configuration/engine_args/#cacheconfig)）。实际压测中就出现过连续 248 步打满 2048 token 预算、但仍有空闲 KV 块的情况。

### 执行模式与多卡并行

天数单卡场景采用 `FULL_DECODE_ONLY` CUDA Graph 模式（通用配置见 [vLLM 引擎与并行配置](https://docs.vllm.ai/en/stable/configuration/engine_args/)）。

将关键数值按作用域串联起来看：**`131072` 是单序列长度上限，`2048` 是每步整批 token 预算，`256` 是每步序列数上限，`64` 是压测客户端并发，`1024` 是压测指定的每条请求输出长度。** 前三者属于服务配置，后两者刻画施加给服务的负载；把它们的**单位、作用对象与时间范围**分清，就能准确理解引擎组批行为。


## 性能指标

![图 1](/images/vllm-params-metrics-roofline/img-1.png)

### 延迟类指标

![图 2](/images/vllm-params-metrics-roofline/img-2.png)

#### TTFT 

TTFT（Time To First Token，首 Token 延迟）：从用户提交请求到收到第一个 Token 的时间。它主要由排队时间 + Prefill 时间 + 网络延迟构成，Prompt 越长，Prefill 越久，TTFT 越大。对于聊天、流式输出这类场景，TTFT 直接决定”响应快不快”的第一印象。

![图 3](/images/vllm-params-metrics-roofline/img-3.png)

####  **TPOT**

TPOT（Time Per Output Token，每输出 Token 耗时）衡量**单个请求在首 Token 之后，平均每生成一个 Token 所需的时间**

$$ \mathrm{TPOT}_i = \frac{\mathrm{E2EL}_i-\mathrm{TTFT}_i}{N_i-1} $$

其中，E2EL 为端到端延迟，TTFT 为首 Token 延迟，$N_i$ 为输出 Token 数。`vllm bench serve` 先为每个成功且 $N_i>1$ 的请求计算一个 TPOT，再对这些值计算 Mean、P50、P99。**每个有效请求贡献一个样本。** ([raw.githubusercontent.com](https://raw.githubusercontent.com/vllm-project/vllm/v0.11.0/vllm/benchmarks/serve.py))

它**反映请求整体的平均输出速度，但会平滑请求内部的短时卡顿**。单个请求 TPOT 为 50 ms，对应首 Token 之后平均约 **20 Token/s**，不能直接写成“20 个汉字/s”：Token 与字符并不一一对应。([docs.vllm.ai](https://docs.vllm.ai/en/latest/benchmarking/cli/))

####  **ITL**

ITL（Inter-Token Latency，Token 间延迟）在该基准中记录**客户端相邻两次流式输出到达的时间间隔**：

$$ \mathrm{ITL}_{i,j}=t_{i,j}-t_{i,j-1}$$

统计时，将所有成功请求记录的间隔汇集起来，再计算 Mean、P50、P99。**每个间隔贡献一个样本，一个请求可以贡献多个样本。** 因此，它更适合观察输出是否平稳，以及是否存在长时间停顿。([raw.githubusercontent.com](https://raw.githubusercontent.com/vllm-project/vllm/v0.11.0/vllm/benchmarks/serve.py))

严格说，这里测量的是**流式输出间隔**：一次输出可能包含多个 Token，此时 ITL 不等于模型内部逐 Token 的生成时间，也不等于纯 GPU Decode 耗时。([raw.githubusercontent.com](https://raw.githubusercontent.com/vllm-project/vllm/v0.11.0/vllm/benchmarks/lib/endpoint_request_func.py))


> *(原飞书内嵌表格略)*


- TPOT 是一个请求在 Decode 阶段的平均速度；
- ITL 保留了 token 间隔的分布，更适合观察流式输出抖动。

#### E2E Latency

端到端延迟（E2E Latency）：从提交请求到收到完整响应的总时间。它可以拆成：

E2E=TTFT+TPOT×(输出 Token 数−1)

这个公式非常实用——它告诉你：短输出场景 TTFT 主导，长输出场景 TPOT 主导。优化时要看清自己的业务落在哪一侧。

代入两个场景对比（设 TTFT =500 ms=500 ms、TPOT =40 ms=40 ms）：

- 短输出（生成 20 Token）：E2E=500+40×19=1260 msE2E=500+40×19=1260 ms，其中 TTFT 占约 40%40%——首字慢用户就先炸了。
- 长输出（生成 800 Token）：E2E=500+40×799≈32460 msE2E=500+40×799≈32460 ms，TTFT 只占约 1.5%1.5%——这时候优化 TPOT 才是正事。

同一套系统，业务形态不同，优化重心天差地别。这也是为什么”先测清楚自己的输入输出长度分布，再谈优化”是铁律。

![图 4](/images/vllm-params-metrics-roofline/img-4.png)


- ITL(Inter token Latency): 解码（decode）阶段每个token的生成时间。一般公式([25])：

![图 5](/images/vllm-params-metrics-roofline/img-5.png)


![图 6](/images/vllm-params-metrics-roofline/img-6.jpg)

- TBT(Time Between Tokens): 生成token之间的时间差，一般指某个token的生成时间。公式： 

![图 7](/images/vllm-params-metrics-roofline/img-7.png)

- TPOT(Time Per Output Token): 所有tokens生成的平均时间，包括首token。公式： 

![图 8](/images/vllm-params-metrics-roofline/img-8.png)

注意：一些应用场景下（比如vLLM中([26])），ITL采用了TBT的计算方式，TPOT采用了ITL的计算方式。

- QPS(Queries Per Second): 每秒处理的请求数量；公式 

![图 9](/images/vllm-params-metrics-roofline/img-9.png)


![图 10](/images/vllm-params-metrics-roofline/img-10.jpg)

- TPS(TokensPerSecond): 每秒吞吐量的总输出 token 数; 公式([27])： 

![图 11](/images/vllm-params-metrics-roofline/img-11.png)

 ，单位tok/s。

![图 12](/images/vllm-params-metrics-roofline/img-12.jpg)

TPS计算示意

- [QPM](https://zhida.zhihu.com/search?content_id=267603145&content_type=Article&match_order=1&q=QPM&zhida_source=entity)(Queries Per Minute): 每分钟处理的请求的数量。
- TP90(Top Percentile): 至少有90%或者99%的请求满足该条件，类似指标还有TP50、TP99。
- [RPS](https://zhida.zhihu.com/search?content_id=267603145&content_type=Article&match_order=1&q=RPS&zhida_source=entity)(Requests per Second): 每秒请求数，用于控制测试时的请求注入速率，也是吞吐量测试的重要参考指标，单位req/s。
- [Ramp Up](https://zhida.zhihu.com/search?content_id=267603145&content_type=Article&match_order=1&q=Ramp+Up&zhida_source=entity): 爬坡测试，在修改RPS来测试服务性能。
- [SLO](https://zhida.zhihu.com/search?content_id=267603145&content_type=Article&match_order=1&q=SLO&zhida_source=entity)(Service Level Objective)：服务质量目标,是确保为客户提供优质服务的关键。例如过去一段时间内请求是否都满足TP99，TPS=20tok/s。
- [MFU](https://zhida.zhihu.com/search?content_id=267603145&content_type=Article&match_order=1&q=MFU&zhida_source=entity)(Model Flops Utilization)：是衡量模型对GPU算力资源使用效率的一个指标([28])。


### 吞吐类指标

#### Request Throughput

请求吞吐表示服务每秒完成多少个请求：

```Plain Text
Request throughput = 完成请求数 / 测试时间
```

单位是 req/s。

它只有在输入、输出长度相近时才有比较意义。每秒完成 10 个短请求，不一定比每秒完成 2 个超长上下文请求更强。

#### Output Token Throughput

输出吞吐表示整个服务每秒生成多少输出 token：

```Plain Text
Output token throughput = 总输出 token 数 / 测试时间
```

单位是 output tok/s。

对于生成式模型服务，尤其是按输出 token 计算产能或成本时，这是最值得关注的吞吐指标。

再次强调：

```Plain Text
1000 / TPOT = 单请求生成速度
Output throughput = 所有并发请求加起来的整机生成速度
```

两者不是同一个概念。

#### Total Token Throughput

总 token 吞吐通常是：

```Plain Text
Total token throughput = Input token throughput + Output token throughput
```

它能描述服务器的总处理量，但不能代替输出吞吐。

Prefill 和 Decode 的计算特征不同。如果输入非常长，Total token throughput 可能很高，但这不代表模型输出能力同样很强。

报告结果时，最好将 Input、Output 和 Total 分开写。

### p50、p95、p99 到底怎么看

百分位数表示有多少比例的请求不超过某个值：

- p50：一半请求不超过这个值，也就是中位数；
- p95：95% 的请求不超过这个值；
- p99：99% 的请求不超过这个值。

例如：

```Plain Text
TTFT p50 = 500 ms
TTFT p95 = 1200 ms
TTFT p99 = 5000 ms
```

可以解读为：

- 大多数用户很快看到首 token；
- 但最慢的约 1% 请求需要等待 5 秒以上。

平均值很容易掩盖少数慢请求。在线服务中，p95 和 p99 往往比 Mean 更能暴露排队、抖动和偶发慢路径。

#### 并发和请求率不是一回事

#### Concurrency

并发表示同一时刻最多有多少请求处于执行或等待状态。

闭环并发测试中，一个请求结束后，客户端通常立即补充下一个请求，让服务持续保持目标并发。

这种测试适合回答：

> 随着并发升高，服务器什么时候达到饱和？

#### Request Rate

请求率表示客户端每秒发起多少个新请求，单位是 req/s。

开放请求率测试更接近真实生产流量，适合回答：

> 当业务以某个 QPS 到达时，TTFT 和 TPOT 能否满足 SLA？

`request-rate=inf` 并不是“无限并发”，而是在并发限制允许的范围内尽快发送请求，尽可能压满服务。


#### 为什么并发越高，吞吐和延迟会同时上升

提高并发后，GPU 可以把更多请求组织成 batch，从而提高硬件利用率和整机吞吐。

但并发继续升高后，请求会等待更久，每个请求分到的资源也会下降，因此 TTFT、TPOT 和 E2E 通常都会变差。

典型曲线大致分为三段：

```Plain Text
低负载：并发增加，吞吐接近线性增长
接近饱和：吞吐继续增加，但延迟开始明显恶化
过载：吞吐几乎不再增加，排队和尾延迟快速上升
```

所以，**最佳运行点通常不是吞吐最高点，而是吞吐增益开始变小、延迟代价开始变大的拐点。**

例如：

```Plain Text
C64：2770 output tok/s，E2E p50 约 5.5 秒
C128：3020 output tok/s，E2E p50 约 10.6 秒
```

并发翻倍后，吞吐只增加约 9%，中位端到端延迟却接近翻倍。

如果是交互式服务，C64 往往比 C128 更合理；如果是完全不关心单请求延迟的离线批处理，C128 才可能更有吸引力。


### 看一份 vLLM 结果时，我通常按这个顺序

1. 看 `completed` 和 `failed`，确认测试有效。
2. 看输入、输出长度，确认结果是否可比。
3. 看 Output Token Throughput，观察总产能。
4. 看 TTFT p50/p95/p99，观察排队和 Prefill。
5. 看 TPOT p50/p95/p99，观察 Decode 速度。
6. 看 ITL p95/p99，判断流式输出是否抖动。
7. 看 E2E，理解完整请求体验。
8. 找到吞吐增益变小、延迟快速恶化的并发区间。
9. 结合 GPU 利用率、功耗、温度和频率解释异常。
10. 检查重复实验的波动，而不是相信单次结果。


#### 几个常见误区

#### 只看最高 output tok/s

最高吞吐点可能已经严重过载。它可以作为极限产能，但不一定适合作为线上配置。

#### 把 Total token throughput 当成输出能力

Total 包含输入 token。输入很长时，这个数字可能非常漂亮，但与模型每秒能生成多少内容不是一回事。

#### 比较不同长度请求的 req/s

`1K/256` 和 `32K/4K` 不是同一种工作负载，必须分场景报告。

#### 只看平均延迟

Mean 正常而 p99 爆炸，往往意味着少部分用户体验非常差。

#### 单次测试就下结论

JIT 编译、CUDA Graph 捕获、缓存冷热、GPU 降频和后台任务都可能污染结果。关键点至少重复三次，并计算波动。

#### 用不同客户端比较推理框架

对比 vLLM、SGLang 等框架时，最好使用相同客户端、相同 tokenizer、相同请求数据和相同到达模式。否则测到的差异可能来自客户端，而不是服务端。

#### 最后给一张速查表


> *(原飞书内嵌表格略)*


如果只想记住最核心的一点：

> 延迟描述单个用户的体验，吞吐描述整套系统的产能；真正适合上线的配置，通常位于两者曲线的拐点，而不是任何单项指标的极值


## Roofline 模型

**折线来自两个上限取较小值：数据供应决定一条斜线，硬件算力决定一条水平线，两者拼起来就是“屋顶”。** 它是理论性能上限，不是实测性能必然达到的曲线。

![图 13](/images/vllm-params-metrics-roofline/img-13.png)

1. **先校正横纵轴**  
容易混淆两个单位相同但含义不同的量：**工作负载的算术强度（Operational / Arithmetic Intensity）** 与 **硬件拐点（Ridge Point，即峰值算力 / 峰值带宽）**。两者单位都是 $\mathrm{FLOPs/Byte}$，但**横轴是前者，后者只是横轴上的一个分界点**（参考 [JAX Scaling Book · Roofline](https://jax-ml.github.io/scaling-book/roofline/)）。

纵轴是计算吞吐量，单位为 **$\mathrm{FLOPs/s}$，不是计算总量 $\mathrm{FLOPs}$**。实测性能表现为坐标上的离散点，而屋顶曲线刻画对应算术强度下的理论上限。

1. **为什么先上升，再变平？**  
用一台**假想机器**来算，数字只用于说明：

- 峰值带宽 $B=10\ \mathrm{Byte/s}$。
- 峰值算力 $C=100\ \mathrm{FLOPs/s}$。

**当** $I=2$ **时：**

每搬运 1 字节，只能支持 2 次运算；每秒最多搬运 10 字节，因此数据供应最多支持：

$$10\times2=20\ \mathrm{FLOPs/s}$$

机器虽然能算 100 次，但数据只够支持 20 次，剩下的算力用不上。

**当** $I=5$ **时：**

同样每秒搬运 10 字节，现在能支持：

$$10\times5=50\ \mathrm{FLOPs/s}$$

所以，**带宽没变，但每字节对应的计算更多，数据供应能支撑的计算吞吐量就提高了**。这对应带宽受限（Bandwidth-bound）的斜线段。([jax-ml.github.io](https://jax-ml.github.io/scaling-book/roofline/))

**当** $I=20$ **时：**

数据供应理论上能支持 $10\times20=200$ 次运算/秒，但机器最多算 100 次，因此只能取 100。

此后再增大 $I$，也突破不了计算能力上限，这就是计算受限（Compute-bound）的水平段。(github.com)

1. **把刚才的逻辑画出来**  
由上述假设直接计算：

```Plain Text
性能上限 P（FLOPs/s）

100 |                ●────────────────
    |              /
 50 |        ●
    |      /
 20 |   ●
    | /
  0 +--------------------------------→ I
        2    5       10          20
                   拐点
```

其数学表达就是


$$\boxed{P_{\mathrm{roof} }(I)=\min(BI,\ C)}$$

拐点满足两个上限相等：

$$BI_*=C \quad\Rightarrow\quad I_*=\frac{C}{B}=\frac{100}{10}=10\ \mathrm{FLOPs/Byte}$$

**因此，横轴不是时间：向右走表示考察算术强度更高的工作负载，不是同一次运行随着时间自动变快。** 双对数坐标下 $P=BI$ 仍是直线，水平上限也仍然水平。

::: tip 工程使用要点
- 屋顶曲线只是理论上限，不保证实测达到；分析时必须同时明确计算精度（FP16/BF16/FP8）与所考察的存储层级（HBM / L2 / Shared Memory）；
- 带宽翻倍（算力不变）会抬高左侧斜线段、使拐点左移，但水平屋顶不变；
- 延伸关联概念：**数据复用**、**计算与访存重叠**。
:::

## 核心算术强度公式

推导 GEMM 算术强度时，有两个最容易踩中的直觉误区——厘清之后，就能从第一性原理理解“为什么 Batching 能显著提速”：

#### 常见计算误区

##### 误区 1：搬运字节不是 `2 * M * K * N`（不是把 256 乘进权重里）

做 `[256, 2048] × [2048, 248320]` 时，**256 个 token 共享同一份权重矩阵 `W[2048, 248320]`**！

- GPU 不需要把 `W` 从显存读 256 遍，而是把 `W` **只读一次**，复用到 256 个输入上；
- 搬运字节是**三个矩阵大小的相加**（读 $X$ + 读 $W$ + 写 $Y$），不是相乘：$\text{Bytes} = \text{dtype\_bytes} \times \big(\underbrace{M \cdot K}_{X} + \underbrace{K \cdot N}_{W\text{（只读一次）} } + \underbrace{M \cdot N}_{Y}\big)$
- 代入数值（BF16 = 2 字节）：

  - `M = 1`：`Bytes ≈ 1.018 GB`（几乎全是权重 $W$ 的 `1.017 GB`）
  - `M = 256`：`Bytes ≈ 1.145 GB`（**仅增长 1.12 倍**，权重仍只搬运 1 GB）

##### 误区 2：FLOPs 是 `2 * M * N * K`，不是 `M * N * (K * K)`

- 结果矩阵有 $M \times N$ 个元素，每个元素是长度为 $K$ 的点积（$K$ 次乘 + $K$ 次加 = $2K$ 次浮点运算），因此 $\text{FLOPs} = 2 \cdot M \cdot N \cdot K$；
- 从 `M=1` 到 `M=256`，**FLOPs 实打实增长 256 倍**。

##### 核心算术强度公式（BF16 下分子分母的 `2` 刚好约掉）

$$\mathbf{\text{AI}_{\text{BF16} } = \frac{2MNK}{2(MK + KN + MN)} = \frac{1}{\frac{1}{M} + \frac{1}{N} + \frac{1}{K} }}$$

> 当 $N, K$ 都很大时，$\text{AI}_{\text{BF16} } \approx \mathbf{M}$：
> 
> - `M = 1` → $\text{AI} \approx \mathbf{1.0}$（极度 Memory-Bound）
> - `M = 4` → $\text{AI} \approx \mathbf{3.8}$（依然 Memory-Bound）
> - `M = 256` → $\text{AI} = \frac{1}{1/256 + 1/2048 + 1/248320} \approx \mathbf{227\text{ FLOPs/Byte} }$（跨过 RTX 4090 拐点 164，进入 Compute-Bound）

#### 进一步延伸到量化选型

- 跨进 Compute-Bound（`M=256`）后，瓶颈转为 **Tensor Core 算力天花板**：
  - 4090 跑 **W4A16 NVFP4（Marlin）** 仍走 BF16 Tensor Core（`165 TFLOPS`），叠加寄存器反量化开销后反而变慢；
  - 切换至 4090 原生支持的 **FP8（W8A8）**，算力天花板直接翻倍（`~330 TFLOPS`），相当于将 Roofline 水平屋顶抬高一倍；
- **结论**：**小 M（Decode `M=1`）拼显存带宽，优先 W4A16 NVFP4；大 M（Prefill / 大并发 `M=256`）拼算力上限，优先原生 FP8 W8A8。**
