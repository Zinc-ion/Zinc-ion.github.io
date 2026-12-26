---
title: "天数 BI-V150 推理优化全记录：从首次 Profiling 到 Triton 内核验收"
date: 2026-11-21
summary: "完整记录 MiniCPM5-2B 在单张天数 BI-V150 上的四项单因素内核与后端改造：长 Prefill Q-Tile 复用、动态 Split-KV、混合批无侵入分流与流水缩短。"
tags:
  - "FlagOS"
  - "Triton"
  - "Split-KV"
  - "CUDA Graph"
  - "vLLM"
featured: false
order: 1
---
# 天数 BI-V150 推理优化全记录：从首次 Profiling 到 Triton 内核验收

> 本文为 [FlagOS 开放计算全球大赛｜MiniCPM5-2B 单卡推理优化](/projects/flagos-minicpm5-2b) 的完整工程深度复盘。

项目只做一件事：**让同一张 BI-V150 上的 MiniCPM5-2B，在赛事规定的负载下处理更多请求，同时把首字延迟降下来，并通过准确率检查。** 我们从记录里找到卡点，再用「只改一件事」的对照去验证；最后用完整负载检查整版。局部实验和整版实验解决的是两个问题，不能互相替代。

阅读建议：花 15 分钟先读第 1、2、7 节，知道整个故事；再按第 3 到 6 节逐条对照代码。第一次不需要读 Triton 的全部矩阵指令。

## 1. 原来跑的是什么？和普通 vLLM 有什么区别？

### 1.1 不是另写了一套 vLLM

赛事镜像里实际安装的 **vLLM 包为 `0.24.0+empty`**，启动记录通常显示引擎版本 `v0.24.0`。`+empty` 是实测包的版本后缀，本项目不能仅凭它断言包的源码与上游某个 wheel 字节一致。另一个经常混在一起的编号是 FlagOS 插件仓库的 commit：赛事工程原始基线是 `13eb9be`，只做 Prefill 分块的 v1.1 是 `9dc7244`，v2.0 运行时是 `b1610e0`，最终候选的打包来源是 `457165a`。**包版本和项目 commit 不是一回事。** 实测版本指纹（包内 `03-evidence/runtime-versions.json`）显示，原始端和最终端的 vLLM、Torch、FlagGems、FlagTree 版本相同。

| 层 | 在这台机器上是什么 | 可以先把它想成 |
|-|-|-|
| 硬件与设备软件 | 天数 Iluvatar BI-V150，单卡 32 GiB；Torch `2.10.0+corex.4.5.0` | 工人和工具箱 |
| 推理服务引擎 | vLLM V1，`0.24.0+empty` | 接单、排队、组批、管理请求的总流程 |
| FlagOS 插件 | `vllm-plugin-FL`，服务前设置 `VLLM_PLUGINS=fl` | 用设备适配的工人和工具，保持原接单接口 |
| GPU 算子层 | 本机的 Triton、FlagGems `5.3.5`，FlagTree `0.7.0+iluvatar3.6` | 真正执行 Attention、矩阵乘等计算的工具 |
| 模型 | MiniCPM5-2B，BF16；42 层，16 个 Q 头、2 个 KV 头，每头 128 维 | 同一本书，换读法，不换书的内容 |

这里所谓「普通 vLLM」是**不特指某一张 NVIDIA 卡或某个上游安装方式的引擎**。HTTP 服务、V1 调度、分块 Prefill、分页 KV、CUDA Graph 这些概念不是本项目新增的。天数环境的变化在插件和设备适配：FL 注册自己的平台和 Worker，由分派去选 Attention 后端。本机的原始 causal GQA 有 vLLM Triton 路径；不能一概说普通 vLLM 只用 FlashAttention，也不能说整个天数版本是从头重写的引擎。

看三处真实入口就够了：

```toml
[project.entry-points."vllm.platform_plugins"]
fl = "vllm_fl:register"
```

位置：纯净插件 `pyproject.toml`（包内 `02-code/pristine-13eb9be/pyproject.toml`），平台插件入口。这个表告诉引擎：加载 `fl` 时去执行名为 `register` 的函数。

```python
# PlatformFL.check_and_update_config 中
parallel_config.worker_cls = "vllm_fl.worker.worker.WorkerFL"

# PlatformFL.get_attn_backend_cls 中
backend_path = call_op("attention_backend", use_mla=use_mla, use_sparse=use_sparse)
```

位置：纯净插件 `vllm_fl/platform.py`（包内 `02-code/pristine-13eb9be/vllm_fl/platform.py`），第 180、276 行。两行来自两个函数，不是连续代码。`register()` 返回 `vllm_fl.platform.PlatformFL`（源码入口（包内 `02-code/pristine-13eb9be/vllm_fl/__init__.py`），第 98 行起）。原天数后端（包内 `02-code/pristine-13eb9be/vllm_fl/dispatch/backends/vendor/iluvatar/iluvatar.py`）第 486 行返回 `TRITON_ATTN`，而最终版本（包内 `02-code/final-457165a/iluvatar.py`）根据开关选择新实现，并保留原回退。

### 1.2 一条请求到底经历什么？

```text
收到问题 → Scheduler 决定这一步让哪些请求各算多少 token
        → KV 管理器分配/查找页 → ModelRunner 整理输入并执行 GPU 计算
        → 有 logits 就采样一个 token → 返回给客户端 → 继续下一步
```

- **Prefill（读题）：**先处理输入，计算并存下每层的 K、V，以及可用于生成首字的 logits。长题可以一段一段读。比如把 16,384 token 拆成若干段；`2048` 在本项目常指一个调度步的 token 预算或某个样本的 chunk，和题目总长度不相等。
- **Decode（写答案）：**已经读过题，普通自回归生成每一步给每个活跃请求新增一个 token。新 token 的 Q 还要看以前存好的 K、V。每步的新 token 很少，历史可以很长。
- **混合批：**同一 GPU 步里，老请求每条写一个字，新请求利用剩余工作预算读一段题。混合是分块 Prefill 的设计用途之一；**把 Attention 内部的计算路径分开**和**把 Scheduler 的整个模型批拆成两步**是两件事。
- **KV Cache：**历史每层的 K、V 相当于已做好的笔记。分页时一个请求持有若干逻辑页；页表像「第几页笔记放在哪个柜子」。本项目常见物理页容纳 **16 token**，不等于 Attention 的 KV tile 为 16；tile 是一次 kernel 循环搬来算的一组元素，可以跨页。
- **Attention：**把 Q 想成「我现在想找什么」、K 是历史笔记的索引、V 是笔记内容。`QK → softmax → PV` 就是给相关笔记打分、把分数变成权重、按权重读内容。Softmax 要归一化；后面讲 split-KV 时，这一点非常重要。
- **CUDA Graph：**提前录下固定形状的 GPU 操作安排，形状匹配时可以复播；输入内容仍然可以更新。赛事 `FULL_DECODE_ONLY` 表示完整图只用于符合条件的纯 Decode，**不代表 benchmark 只测 Decode**。

看成绩时分清：**TTFT** 是客户端从发出请求到第一个 token；**TPOT** 是首字之后平均每个输出 token 的时间；**总吞吐**把输入和输出 token 都除以整轮时长。TTFT 可以因排队变短而改善，即使单步采样并未变快。

## 2. 第一次 Profile 到底看到了什么？

### 2.1 11 月 9 日：第一次留存的纯 Decode 窗口

64 条合成请求，每条 4096 个输入 token，输出上限 512。等 `running=64, waiting=0` 后，采 **3 个纯 Decode 步**就停止。可见的 top-k/top-p 采样内核累计 **18.83 ms**，在当时的 profiler 表里占 **73.3%。这回答了「采样路径里面谁最重」，没有回答整轮 GPU 时间花在哪**，也不是官方 4k benchmark。纯 Decode 的 FULL 图可以缺图内事件；刚好最清楚的一段可能是在图外做采样。先记录这个线索，不拿它当作换 sampler 的理由。原始报告与 trace（包内 `03-evidence/01-first-decode-profile/REPORT.md`）

### 2.2 11 月 12 日：推动 Prefill 优化的第一份混合批证据

客户端用 4096 输入、1024 输出、并发 64、计划 256 prompts 的 4k 参数；**trace 只采三个模型步**，并没有完整跑完这个场景。三个执行标记对应 1 新＋9 已缓存、0 新＋10 已缓存、1 新＋10 已缓存；它们是三个步的批次构成，不能相加说成 31 个不同请求。触发记录来自一个早期 mixed 分路试验，不能贴上「未经改动的官网基线」标签。也不要把输入总长 4096 当成这几步每批实际算了 4096 token。

| 这三个步的可见 kernel 累加 | 调用次数 | 累加耗时 |
|-|-|-|
| Prefill 相关的 2D `kernel_unified_attention` | 126（42 层 × 3 步） | **960.33 ms** |
| 同名的 3D Attention，另外算 | 126 | **33.88 ms** |
| 全部 `kernel_unified_attention` | 252 | **994.20 ms** |
| `mm_kernel`（GEMM，矩阵乘） | 504 | **312.02 ms** |
| 所有可见 GPU kernel | — | **1364.05 ms** |

怎么从同名 kernel 分出两条路？`grid` 是启动多少块的三维形状。这个 trace 的 2D 路径第三维是 1，3D 分段路径第三维是 16。按它分组得到上表；可直接打开的重算 JSON（包内 `03-evidence/02-first-mixed-profile/trace-by-grid.json`）里还有每种 grid 和采样标记。

**能下的结论：这三步里，Prefill 相关 Attention 值得优先查。**`960.33 ÷ 1364.05 ≈ 70.4%` 是这个窗口中可见 kernel **时间之和**的比例。多个核若重叠，同一时段会被分别计入时间和；排队、HTTP 和没被导出的事件也不在分母。`960/(960+312)` 更只统计了两个类别。两种都不能写成「占端到端 75.5%」。

## 3. 第一项改动：让长 Prefill 的多个 Q 一起读历史 KV

### 原来怎么做？为什么慢？

原始 Triton GQA 路径在这套 16Q/2KV（每个 KV 头服务 8 个 Q 头）形状下，`BLOCK_M=16`，所以一个 CTA 处理 `16/8=2` 个不同位置的 query；默认 Prefill KV tile 是 `32`。一个 **CTA** 可以先想成一组同时协作的 GPU 线程。长 Prefill 中，有一大串 Q 都要看很多相同的历史 KV。两条 Q 一组，历史笔记会被很多不同的组分别读。这里说的是 CTA 的逻辑加载和复用机会，不能直接推出显存总线每次都重读。

```python
num_queries_per_kv = num_query_heads // num_kv_heads
BLOCK_M = (
    16 if num_queries_per_kv <= 16 else triton.next_power_of_2(num_queries_per_kv)
)
BLOCK_Q = BLOCK_M // num_queries_per_kv
```

位置：安装版 `vllm/v1/attention/ops/triton_unified_attention.py`（包内 `02-code/installed-vllm/triton_unified_attention.py`） 第 857–863 行；默认 KV tile 在第 762–777 行的 `_get_tile_size`。

### 为什么这样改？最后怎么改的？

想象 16 位同学都要看同一批资料。让 16 位坐一桌，在本桌内就可以一起用已经拿过来的资料；比每两位一桌更容易摊薄搬资料的开销。另一方面，把一趟处理 32 条 KV 记录改成 64 条，主要是减少来回拿的次数，**不会把必须访问的历史条数变成一半**。拿太多还会挤桌面，对应 GPU 的寄存器或共享内存压力，所以候选必须试出来，不能只按「更大」选。

```python
# paged_gqa_prefill 的默认 launch 参数
block_m=128,
tile_size=64,
num_warps=4,

# 函数体
block_q = block_m // 8
grid = (query.shape[0] // block_q + len(metadata.seq_lens), 2)
```

位置：`prefill_tile.py`（包内 `02-code/final-457165a/prefill_tile.py`） 第 23–42 行，参数在第 32–34 行；上面两段为原文节选。`128/8=16` 个 Q 位置；grid 的最后一个 `2` 对应两个 KV heads。改的是 launch 几何，核心仍调用原来的 `kernel_unified_attention`。`_can_tile()` 和 `_can_paged_gqa()`（第 158 行起）只让满足形状、dtype 等约束的输入进入，其余回退。Prefill 分块先在 `9dc7244` 定版。

### 有什么证据？

代表单层形状：BF16，**2048 个新 Q token、16384 总长度**（含 14336 历史）。原实现 **65.64 ms**，`BLOCK_M=128 / KV_TILE=64 / 4 warps` 为 **20.08 ms**，约 **3.27×**。候选里同为 `BLOCK_M=64 / 4 warps`，KV tile 从 64 加到 128，反而 **31.24→91.73 ms**，实测共享内存从 33,280 变到 66,560 字节；这至少证明更大 tile 不保证更快，不能只凭资源数指认唯一原因。对 vLLM 输出和抽样 FP32 参考做过比较。单层原始候选表（包内 `03-evidence/03-prefill-tile/prefill-main-selected.json`）

这是**单层、代表形状、整组 launch 参数变化**的证据，不是 16k 整场变快 3.27 倍，也不能拆出 Query tile 单独贡献百分之多少。

## 4. 第二项改动：给纯 Decode 的长 KV 分工

### 原来怎么做？为什么慢？

纯 Decode 每条请求只有 1 个新 Q，但要扫很长的历史。原 vLLM 在合适条件下**已有** 3D split-KV；历史纯 Decode 的匹配映射确实观察到 16 段的路径。我们的早期自适应原型不是一上来就更快：在 `64×4k` 只选 1 段，在 `31 有效／32 物理×16k` 只选 2 段，几个线程块得各自扫很长一段。把策略计算隔离后，自动选择和固定同一段数的差别只有约 **2–4 μs**；大头是 `partial` 真正扫 KV 的工作。由此先改**工作分配**，而非先改「选档代码」的开销。固定段数对照及负结果（包内 `03-evidence/04-decode-splits/REPORT.md`）

### 怎么分？为什么不能直接平均？

把一长排历史拆成几个小区块，每组线程并行算一段的 partial，再把结果归并。直观例子：所有权重相同时，第一组的两个值为 `0、2`，第二组的一个值为 `8`。组均值 `1` 和 `8` 直接平均是 `4.5`，正确总均值是 `(0+2+8)/3≈3.33`。Attention 的权重更复杂，所以每段保留局部最大值、指数和与加权和，用 FP32 跨段缩放后再归一化。段数过多也可能增加 partial 启动和中间结果开销；最终不是给所有请求无脑开满 16 段。

```python
splits = tl.maximum(
    tl.cdiv(lengths, chunk_balance), tl.cdiv(lengths, chunk_occupancy)
)
if MIN_SPLITS == 4:
    splits = tl.where(splits <= 4, 4, tl.where(splits <= 8, 8, 16))
tl.store(Splits + rows, tl.maximum(splits, MIN_SPLITS), rows < B)
```

位置：`adaptive_decode.py`（包内 `02-code/final-457165a/adaptive_decode.py`） 第 14–43 行的 `choose_splits`，节选删除了中间说明注释。前面计算有效 KV 长度、长短差、有效 batch 和可用执行单元得到两个候选切分；GPU 每次读取**真实**长度，忽略图 padding 的空行。第 137 行 `decode_reduce` 的 `exp(maxima-maximum)` 将各段放到同一个尺度，第 159 行 `update_splits` 启动选择 kernel。因此「GPU 动态」确实在 GPU 上选，不让图录制时的假长度决定所有后续批次。

最后 v2.0 把路径落到 `TILE16 / 8 个有效 head 行 / 2 warps / 1 stage`。这和**第 6 节的 Prefill 单级流水是两个 kernel 中各自独立的事**。纯 Decode 的使用门槛和最终 launch 参数在 `decode_tile.py`（包内 `02-code/final-457165a/decode_tile.py`） 第 107–121、174–198 行。传入的是一个 token 的 query；过不了门槛就让原路径处理。

### 有什么证据？

- GPU 数值和图回放 **48 组**通过（42 组候选、6 组回退）；还测试了同一张图里的真实序列变短后再恢复。它证明选中的形状能够正确运行，不能代替模型答题评测。
- 组合调优相对**早期同用途 Decode 候选 `3be0884`**，两个代表形状的微基准延迟降 **43.40% / 42.62%**。这不是动态分段单项的收益，也不是相对官网的整场分数。详细实验（包内 `03-evidence/05-decode-kernel/REPORT.md`）
- 本包中的 v2.0（包内 `02-code/v2-b1610e0/adaptive_decode.py`） 与最终版（包内 `02-code/final-457165a/adaptive_decode.py`） 的 `adaptive_decode.py` 字节相同。后来新增的是**混合批也能调用此路径**，而不是把这组历史数字再当成一次新收益。

## 5. 第三项改动：混合批里只改 Attention，别动整批调度

### 为什么先看队列，而不是直接改 Scheduler？

旧 16k 运行时 `b1610e0` 的**服务端**平均 TTFT 是 **267.56 s**，首次排队 **257.98 s**。这很像在柜台前等了很久，不能直接怪收银员录单太慢。逐步诊断确实发现两个阶段：最初即使有空闲 KV，被运行请求吃掉了本步 token 预算；接近满载时，队首 16k 请求要 **1024 块**，一个具体步只剩 **688 块**。后者是真的 KV 准入限制，前者不是。稳态 FULL Decode 下未观察到持续的主流供给空档；另有首次新形状约 3 秒的局部准备停顿，与 JIT 编译活动同窗。**长排队、KV 真不足、CPU 忙，是三种不同问题。** 逐步诊断（包内 `03-evidence/06-queue-diagnosis/REPORT.md`）

### 原来的混合路径在哪里浪费？为什么不直接拆 Scheduler？

原先纯 Decode 快路径要求整批 `max_query_len == 1`。一条较大的 Prefill 进来，整批最大 query 就超过 1；本机的原混合 2D 路径让单 token Decode 行也用 2D 扫长 KV。把混合工作在固定输入下完整拆成两个 ModelRunner 步，会同时改变 Attention、图复播和物理形状；虽然一个形状的净设备时间 **494.83→251.75 ms**，也不能据此确定哪一项贡献最大。

关键反证是**单层三路对照**：29 条长 KV 的单 token 行＋2019 个 Prefill token，原混合 2D **8.916 ms**，仅拆开且两边仍用 2D **10.358 ms**，单 token 行改用 split-KV 后 **3.102 ms**。所以值得改变的是**如何执行这些单 token 行**。实际试过保守的 Decode-first Scheduler 策略，但短窗正序有请求首字变慢，反序 B 触发异步调度断言，未获完整复验；该策略没交付。三路算子对照（包内 `03-evidence/09-mixed-operator/REPORT.md`） · 未交付的调度试验（包内 `03-evidence/07-not-shipped/split-scheduler-ba/REPORT.md`）

### 最后具体怎么做？

```python
starts = common_attn_metadata.query_start_loc_cpu[: requests + 1].numpy()
# …省略已有 offsets 合法性检查…
wider = np.flatnonzero(np.diff(starts) != 1)
if not wider.size:
    return base
batch = int(wider[0])
if not 16 <= batch <= min(64, base.seq_threshold_3D):
    return base
```

位置：`decode_tile.py`（包内 `02-code/final-457165a/decode_tile.py`） 第 44–95 行的 `IluvatarDecodeTileMetadataBuilder.build`，上面是第 65–73 行节选。`starts` 像每个人在长表格上的起始行号。譬如 `[0,1,2,2048]`，相邻相减得 `[1,1,2046]`，前两条是单 token。例子只有两条，达不到真实门槛 16，实际不会命中。真实候选还检查最大 query 长度、各项 causal/形状条件以及 KV 布局，避免为任意形状分路。

`forward()` 在同一次 Attention 调用里把 `query[:batch]` 交给 `_run_split_kv`，把 `query[batch:tokens]` 交给 `paged_gqa_prefill`，分别写回原输出的对应片。看同文件（包内 `02-code/final-457165a/decode_tile.py`）第 136–165 行。它为整个混合步构建一次 GPU 分段计划，供模型各层使用；**不重排、不延后 Prefill、不拆 Scheduler 批、不让 mixed 用 FULL 图**。此外，Decode 输出仍在整个混合模型步完成后才返回；之前「先执行纯 Decode」的 99.51 ms 就绪时间不能挪到这里。

### 有什么证据？

同一真实模型混合步、同输入和 KV、同 `NONE` 模式，只切换这条 Attention 路径：**494.85→252.91 ms，9/9 对更快**；29 条贪心输出一致，logits/KV 写入按预设数值门槛核对，**这里不是逐元素完全一致**。回放（包内 `03-evidence/10-mixed-runner/REPORT.md`） 之后同一热态 16k 短窗正反序观察到约 **74% 混合步命中**，总吞吐改善 **23.27% / 10.56%。收益方向复现，幅度有波动，且短窗统计含已计算但未完成请求的逻辑输入进度，不是完整官方轮次**。在线反序证据（包内 `03-evidence/12-mixed-short-ba/REPORT.md`）

## 6. 第四项改动：让 Prefill 的软件流水更短

### 怎么发现问题、怎么缩小范围？

混合 split-KV 有效之后，重新按阶段看还有什么最重。Prefill 和混合步里 Attention 仍明显重。固定 **2048 个新 Q token**，只加历史 KV；从 0 历史到 14336 历史，原单层耗时约 **1.49→20.14 ms**。网格和 tile 不变。把物理历史页复用、缩小工作集后保留了约 **96% 的时延增长斜率**；只读探针更平缓。这不能给 QK、softmax、PV 或显存读量分别计账，但说明「只怪页不连续／HBM 读」讲不完整，值得看 tile 内的计算、搬运和等待。前缀长度实验（包内 `03-evidence/14-prefill-prefix-length/REPORT.md`）

拿搬料举例：安排三组原料提前摆好，希望计算时永远有料。实际这条天数编译路径多出异步搬料及等待指令；如果某环节每轮很快就得等到上一组数据就绪，提前铺好更多并不一定帮忙。**编译产物给出这个方向的线索，CUDA event 对照才给出速度差。** 本例不能支持「流水越少就越好」，也没有证据分配每条等待指令的实际耗时。

```python
PREFILL_SINGLE_STAGE_ENV = "VLLM_FL_ILUVATAR_PREFILL_SINGLE_STAGE"
_PIPELINE_OPTIONS = (
    {"num_stages": 1} if os.environ.get(PREFILL_SINGLE_STAGE_ENV) == "1" else {}
)
```

位置：`prefill_tile.py`（包内 `02-code/final-457165a/prefill_tile.py`） 第 17–20 行读取开关，第 115 行把 `**_PIPELINE_OPTIONS` 传给原上游 kernel。A 不传 override，归档编译产物确认是默认 **3 stages**；B 传 `num_stages=1`。固定数学、tile、模型、KV 布局和 split-KV，控制变量只有这项编译设置。`num_stages` 是**同一次 kernel 的软件流水深度**，不是改模型层数，不是改 Prefill chunk 数，也不是让 GPU 每次少算两段 KV。

### 验证按三个台阶走

| 台阶 | A 和 B 怎么比 | 实测 |
|-|-|-|
| 单层 kernel | 相同 2048 query＋14336 历史 KV，只改 stages | **20.15→8.93 ms**；同输入的算子输出一致 |
| 真实模型回放 | 同 Worker、固定输入和分页 KV，只切 Prefill stages；混合两边都开启 split-KV | 纯 Prefill 整步 **975.60→495.49 ms**，混合整步 **1041.05→568.93 ms**；所测 logits、贪心 token 与 42 层当步计划 KV 写入逐元素一致 |
| 完整官方 16k | A=3、B=1，混合 split-KV 都开；各四轮、用后 3 轮；交换跑的顺序再测 | A→B **2184.62→3024.84 tok/s（+38.46%）**；B→A **2184.06→3019.45 tok/s（+38.25%）** |

单层和编译证据（包内 `03-evidence/15-prefill-compiler-stages/REPORT.md`） · 真实模型回放（包内 `03-evidence/16-prefill-real-model/REPORT.md`） · 完整正序（包内 `03-evidence/17-full-16k-ab/REPORT.md`） · 完整反序（包内 `03-evidence/18-full-16k-ba/REPORT.md`）

反序里排队同一批 prompt 的首字中位数 **261.66→184.36 s**，P95 **377.22→251.26 s**，两边每个计分轮都是 **4 次 KV 抢占**。这说明这个优化的收益**没有伴随抢占次数下降**，也不是靠增加一个很大的 KV 池；反序实际池大小有 96 token 小差异，已记录，未为抹平而改参数。更快推进 GPU 工作可以让队伍更快向前，但不能把每条请求的首字改善都归因于同一个因素。前次变慢的 9 对里只有 2 对反序还变慢，两条在候选的入队顺序也更靠后。

## 7. 整版验收：把分开的实验接回一个候选

| 验收项 | 官网天数公布的参考（同一场景） | 最终候选实测 | 怎么读 |
|-|-|-|-|
| 4k 总吞吐 | 2028.01 tok/s | **3878.09 tok/s** | **+91.23%**；每轮 256 请求完整结束 |
| 16k 总吞吐 | 915.15 tok/s | **3019.45–3024.84 tok/s** | **+229.94%–230.53%**；两个顺序各 4 轮、每轮 128 请求 |
| 4k 客户端平均 TTFT | 11.57353 s | **4.43152 s** | 约 **−61.7%** |
| 16k 客户端平均 TTFT | 599.26203 s | **165.11468–165.48289 s** | 约 **−72.4%** |
| Math500 Level 3 | 门槛 ≥95% | **101/105（96.19%）** | 达标；比历史 v2.0 的 102/105 少对 1 题，不能写「无精度损失」 |

这里的官网数字是赛事页面历史存档（包内 `03-evidence/FLAGOS_SEASON2_TRACK2.md`）公布的参考，不是组委会已经复核过本包，也不同于我们自己跑的纯净 `13eb9be` 或历史 v2.0。若换成**同卡历史 v2.0**作分母，4k 吞吐 `3075.67→3878.09` 是 **+26.09%**，16k `1957.87→3019.45–3024.84` 是 **+54.22%–54.50%**。**+230%、+54%、+38% 各有不同分母，不能相加**。第一次看表时，可以先问自己「谁除以谁」再解释结果。

赛事性能按原脚本每组 4 轮、第 1 轮排除，取剩下 3 轮等权平均。源码 `benchmark_throughput_serve.py`（包内 `02-code/final-457165a/benchmark_throughput_serve.py`） 第 47、50、388–396 行分别是 `RUNS`、`SKIP_FIRST`、汇总。图外 Profiling 诊断不作为正式轮次成绩。Math500 的 105 条预测、105 条评审齐全，题级对照为两版都对 100、都错 2、候选由对变错 2、由错变对 1。4k 和准确率报告（包内 `03-evidence/20-final-4k-math500/REPORT.md`）

**性能和精度属于同一套候选吗？** 是。4k/Math500 和两次 16k 实测控制脚本的提交号不同，但运行时清单的 **208 项文件／符号链接和官方 benchmark** 逐项相同；候选 B 和 4k/Math500 都开四个优化开关，服务 argv 相同。16k 实测附加了只读请求遥测，4k/Math500 和发包启动器不开；没有用它改调度。候选 ZIP 从 `457165a` 打包，用模拟 `vllm` 验过实际 argv；这是打包一致性检查，不是解包后又跑了一次 GPU 评测。逐项核对（包内 `04-delivery/REVIEW.md`） · 最终候选 ZIP（包内 `04-delivery/tianshu-prefill-decode-v2.1-candidate.zip`）

## 8. 为什么到这里可以收口？还有哪些话不能说？

- **测到了整版收益，也有强单项证据。** Prefill 单级流水有单层、模型步和正反序端到端；混合 split-KV 有三路算子、同模型步和方向一致的短窗；纯 Decode 有独立 kernel、数值、图回放和标准负载历史证据。它们已经足以说明为何选择这些改动。
- **没有把所有尝试混进最终包。** Scheduler 拆批反序失败，未采用；页表、KV 准入、RoPE/KV、量化方向的试验留作反证或研究线索，不算最终收益。局部 trace 的空白不等于 GPU 闲。单级之后新的诊断仍看到长前缀 Attention 随历史增长，GEMM 约 104 ms/步，`gate_up_proj` 约 52 ms/步；它只是下一步候选，没有被改进或计入交付收益。新阶段 profile（包内 `03-evidence/19-single-stage-profile/REPORT.md`）
- **若非要继续做单项归因**，下一份缺口最清楚：固定最终 `num_stages=1`，只切混合 split-KV，做完整 16k 对照。我们没有做这次新实验，所以不报告它在最终配置中的独立整轮贡献。
