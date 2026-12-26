---
title: "InferRSI 02 · CUDA 底层架构与核心算子：Hopper、Blackwell、MLA 与 MoE"
date: 2026-12-14
summary: "整理 Hopper (SM90a) 与 Blackwell (SM100a) 架构差异、FlashMLA/DSA 字节布局契约、Fused MoE Grouped GEMM 与 nsys Host 定量诊断。"
tags:
  - "InferRSI"
  - "CUDA"
  - "Hopper"
  - "Blackwell"
  - "MLA"
  - "MoE"
featured: false
order: 3
---
# InferRSI 02 · CUDA 底层架构与核心算子：Hopper、Blackwell、MLA 与 MoE

> **来源说明**：本文为阅读与学习开源项目 [InferMatrixLab/InferRSI](https://github.com/InferMatrixLab/InferRSI) 及 [OpenRSI-AI-Infra-Bench](https://github.com/OpenRSI-Foundation/OpenRSI-AI-Infra-Bench) 过程中整理的结构化工程笔记，聚焦源码锚点与可验证避坑清单。

::: info
**定位与范围**：本篇系统提炼 InferRSI `systems/platforms/cuda/` 下全部 6 份核心 Skill 及 4 份底层 CUDA 依赖 Record（FlashAttention、FlashInfer、PyTorch CUDAGraph Trees、Triton）。
**证据边界提醒**：原库中这 10 份条目均标注为 `candidate / source_grounded / not_run`（基于 PTX ISA、NVIDIA Tuning Guide、DeepGEMM、CUTLASS、FlashMLA、FlashInfer、vLLM、DeepEP、TensorRT-LLM 等源码与官方文档的静态蒸馏，未包含本机 GPU 实测收益），使用时须在本机目标卡上按验证清单复核。
:::


---

## 全篇知识地图

| **模块** | **对应 InferRSI Skill / Record** | **解决的核心问题** | **典型适用场景** |
|-|-|-|-|
| **Hopper SM90/SM90a** | `reason-hopper-kernels` | TMA/mbarrier/WGMMA 生命周期、寄存器与 SMEM 联合预算、FP8 缩放 | H100/H200 GEMM 内核诊断、从 Blackwell 反向适配检查 |
| **Blackwell SM100/SM100a** | `reason-blackwell-kernels` | `tcgen05.mma`、TMEM 累加器、1-CTA vs 2-CTA、CLC、原生 NVFP4/MXFP4 | B200/GB200 内核推理、从 SM90 迁移到 SM100 |
| **MLA / FlashMLA / DSA** | `reason-mla-kernels` | DeepSeek Absorbed-KV 格式断代、DSA 索引契约、Split-KV 调度、FlashInfer Batch-MLA | DeepSeek V3/V4 系列 MLA & Sparse MLA 解码与预填充优化 |
| **Fused MoE & Grouped GEMM** | `reason-moe-kernels` | Grouped GEMM 布局选择、per-group Scale Factor、vLLM padding/scratch、DeepEP SM 竞争 | MoE 模型 Prefill/Decode 融合算子与 EP 并行调优 |
| **Attention 次级瓶颈** | `diagnose-attention-bottlenecks` | IO 缩减（FlashAttention 化）后暴露出的标量、并行度、Tile、异步调度与 FP8 瓶颈 | FlashAttention 1/2/3 思想迁移与定制 Attention 调优 |
| **Host/CPU 开销定量诊断** | `host-overhead-profiling` | 用 `nsys` 定量判定 GPU 空闲是否由 Host 引起，以及 NVTX 逐项回归归因 | 高并发或小 batch decode 出现明显 GPU Idle / Launch 瓶颈 |
| **底层依赖契约（4 份）** | `flashattention` / `flashinfer` / `pytorch` / `triton` records | 跨代分发、cuDNN planner 限制、CUDAGraph Trees 重编译与生命周期、带宽融合资源极限 | 上游依赖升级审计、CUDA Graph 捕获失效排查 |

---

## Hopper（SM90/SM90a）与 Blackwell（SM100/SM100a）内核推理

### 两代架构的核心机制与迁移铁律对比

| **维度** | **Hopper (`sm_90a`, H100/H200)** | **Blackwell (`sm_100a`, B200/GB200)** | **关键避坑点** |
|-|-|-|-|
| **核心 MMA 指令** | `WGMMA`（Warpgroup 级异步 MMA） | `tcgen05.mma`（UMMA，**单线程发射**） | **`sm_90a` WGMMA 在 SM100 上根本不可执行**；两代必须独立编译和设计流水线 |
| **编译目标硬门槛** | 必须架构特化 **`sm_90a`** | 必须架构特化 **`sm_100a`** | 仅编通用 `sm_90` 或 `sm_100` 会丢弃 WGMMA / `tcgen05` / block-scaled 指令，或静默回退到 SM80 `mma.sync` |
| **累加器存放位置** | **Warpgroup 寄存器**（极易受寄存器压力和 spill 制约） | **TMEM（Tensor Memory）**（专用片上张量内存） | 照搬 SM90 寄存器累加 tiling 到 SM100 会浪费寄存器并拉垮 Tensor Core 利用率 |
| **协同调度原语** | Thread-block Cluster + TMA Multicast；静态 Persistent | **1-CTA vs 2-CTA Cluster MMA**（`cta_group::1/2`）+ **CLC（Cluster Launch Control）** 动态窃取 tile | 奇数/极小 grid 误用 2-CTA 会降 wave occupancy；总 tile 少于 SM 数时 CLC 无法创造并行度 |
| **量化与 Scale** | 软件 E8M0 表示（**非**原生 block-scaled WGMMA），需严控 scale 布局与 promotion | 原生硬件 dense block-scaled MMA（`mxf4nvf4`/`mxf8f6f4`）：**NVFP4 用 16-elem UE4M3**；**MXFP4/MXFP8 用 32-elem UE8M0** | 必须严格匹配硬件 TMEM scale-factor swizzle layout，否则静默算错；更窄 FP4 group 会抬升 scale 带宽，outlier 层易精度崩 |
| **同步与生命周期** | TMA + `mbarrier`（full/empty stage、transaction bytes、复用 phase）+ WGMMA completion + epilogue-store | 上述基础上额外严管 **`tcgen05.alloc`/`dealloc` 作用域**、**`tcgen05.commit`** mbarrier 到达，及 `tcgen05.ld → SMEM → TMA store` | 先闭环 producer/consumer 所有权与 phase，再调 pipeline stage 深度；`alloc`/`dealloc` 不匹配会静默破坏 TMEM 或死锁 |

### 实战排查决策树（5 类典型信号）

1. **前置契约（不动代码先冻结 4 件事）**

   - 核实实际 GPU SKU、CUDA Toolkit、`arch=sm_90a` / `sm_100a` 编译标志与 PTX/SASS 实测指令（`import` 成功或通用 dispatch guard 均不能证明特化路径被选中）。
   - 锁定 shape/strides/alignment、operand/scale/accumulator/output dtype、grouping/masking、epilogue 及数值容差。
   - **严格切分计时边界**：将 kernel steady-state 与 quantization、layout conversion、TMA descriptor update、JIT、CUDA Graph capture、host launch、端到端请求耗时分开统计。
2. **信号 → 动作 → 反信号速查表**

| **观测信号** | **首选排查与优化动作** | **典型反信号（何时适得其反）** |
|-|-|-|
| TMA/MMA stalls、脏数据、hang、尺寸敏感故障 | 先修 stage ownership、`mbarrier` phase、`tcgen05.commit` 可见性与 2-CTA peer arrival | 把合理的数据依赖等待误判为“stage 不够”，盲目加 stage 反而挤爆 SMEM/TMEM |
| 高寄存器、spills、低 resident work | Hopper：收缩 live range / tile / unroll；Blackwell：将累加器从寄存器迁到 TMEM 并重平衡 epilogue warps | 硬设 register cap 可能加剧 spills；Blackwell 过大 tile 耗尽 TMEM columns 或堵死 `tcgen05.ld → SMEM → TMA store` |
| 长独立 K-loop 出现 load/compute gap | 先证实独立性，再尝试 +1 input stage 或调整 warp-specialization 角色配比 | 短 K-loop 或增加 stage 导致 SM residency 掉档时会变慢 |
| 低利用率、thin/grouped GEMM、长尾波（long last wave） | 评估 tile/raster/grouping、split-K reduction 开销；SM100 对比 CLC vs 静态 persistent，小 M/奇数 grid 从 2-CTA 退回 1-CTA | Persistent kernel 和 CLC 无法无中生有创造并行度；split-K 额外引入 reduction 与数值精度义务 |
| FP8/FP4 数值漂移或 E2E 加速消失 | 单次只改一个 scale/layout/promotion 项；若预处理占主导，将 activation quant + scale packing 融进前序 norm/activation | 只看 kernel 计时忽略 quant/convert 造成“虚假加速”；在 HBM3e 小 batch decode 带宽/launch 受限时微调 MMA tile 的 E2E 收益为零 |

1. **不可跳过的验证顺序**

   - ① 对 frozen reference 测全边界：non-divisible M/N/K tails、zero/short K、stage wraparound、多 work tiles、grouped offsets、odd cluster grids、scale swizzle layout；
   - ② 检查实机 PTX/SASS 与 `ncu` 指标（`tcgen05`/WGMMA pipe utilization、TMEM load/store stalls、mbarrier waits、register spills、cluster launch efficiency）；
   - ③ 在完整 `conversion + setup + GEMM + reduction + epilogue + sync` 边界下做端到端计时。


::: info
**语料防踩坑提醒**：`mit-han-lab/KernelWiki` 是 Blackwell-first 的知识库，其文档 frontmatter 的 `SM90` 标签、`verified` 标记与代码片段**不能证明 Hopper 兼容**，绝不可跨代直接套用。
:::


---

## CUDA MLA / FlashMLA / DSA 与 Batch-MLA 内核契约


::: info
对应 Skill：`reason-mla-kernels`（出处：`deepseek-ai/FlashMLA@98cea922` & legacy `ba89a346`、`flashinfer-ai/flashinfer@e50e8b05`、`NVIDIA/cutlass@fec108a5`）。
**术语边界**：本节 **DSA 严格指 DeepSeek Sparse Attention（token-level top-k sparse MLA）**，不同于 3-branch Native Sparse Attention（NSA）。
:::


### 版本断代与 Absorbed-KV 字节布局（绝不可混用）

- **工具链与版本断代**：

  - FlashMLA 在 `98cea922`（2026.09.30 后）**移除了 Hopper 与 V3/V3.2/V4.0 支持**；Hopper / V3.2 必须锁定 `ba89a346`。
  - CUDA `13.1` 走 FP32 widening fallback，**`CUDA 13.2+`** 才在 FlashMLA 量化 decode 中启用原生 `cvt.rn.bf16x2`。
- **四种互不兼容的 Absorbed-KV 格式**（`h_kv == 1` absorbed MQA，`d_qk == 512`, `d_v == 512`）：

| **格式名称** | **每 Token 字节数** | **结构与约束** | **致命陷阱** |
|-|-|-|-|
| **Legacy Hopper V3.2 `fp8_ds_mla`** | **656 B** | 512 e4m3 + 4 fp32 + 64 bf16 RoPE | 与 V4.1 格式完全不兼容（Hopper 2-CTA DSM crossover 约 \~50 cyc dequant vs \~34 cyc MMA） |
| **V4.1 SM100 FP8** | **528 B** | 含 `KVCachePart` 非对称 CTA0/CTA1 scales | 不可喂给 legacy V3.2 kernel |
| **V4.1 SM100 FP4 `extra_k_cache`** | **288 B** | 仅用于额外稀疏槽位 | **严禁**作为主 `k_cache` 传入 |
| **Packed FP8** | **576 B** | 紧凑打包布局 | 需与 caller 视图严格匹配 |

### DSA、Split-KV 与 FlashInfer Batch-MLA 的 8 条硬约束

1. **Decode 索引哨兵**：`indices` 须预编码为 `page_block_idx * page_block_size + offset`；decode **仅把 `-1` 当作无效索引**，不做正数上界检查——传入正数越界索引会直接触发 **OOB TMA 读**。同时 FlashMLA decode **不读取**`block_table` 和 `cache_seqlens`。
2. **`FlashMLASchedMeta` 静默陈旧风险**：复用 `FlashMLASchedMeta` 时运行时**不校验**`topk_length`/`extra_topk_length` 内容是否变化，长度变了不重算会静默重放旧 split-KV 分区。
3. **轴序与整除要求**：FlashMLA decode 的 `softmax_lse` 经 C++ `transpose(lse, 1, 2)` 返回 **`[b, h_q, s_q]`**（与 `out [b, s_q, h_q, d_v]` 不同）；batchless `sparse_prefill_fwd` 强制 **`topk % 64 == 0`**；融合 `norm+RoPE+attn+O-RoPE+cast` 依赖 CUDA-only 的离线 `q_b_proj`/`wv_proj` 权重置换。
4. **Split-KV 开关公式**：`enable_split_kv = !enable_batch_invariant && !(topk + extra_topk <= 640)`；超过 640 且不要求 batch-invariant 时才开启 split-KV；单 warp `get_mla_metadata_kernel` 将 `cur_s_k == 0 -> 1`，`fixed_overhead_num_blocks` 区分 5 vs 3。
5. **PDL Combine 禁 `__ldg`**：`combine.cu` 为兼容 Programmatic Dependent Launch（PDL）**显式避免 `__ldg`** 加载；CUTLASS `Sm100MlaPersistentTileScheduler` 在 `sm_count % size<0>(cluster_shape) != 0` 时存在回退路径。
6. **FlashInfer Batch-MLA 声明式门控（`MLAPlanCapabilities`）**：9-backend auto 会显式拦截不合法组合（如 `skip_softmax and lse_mode != "none" and not supports_skip_softmax_with_lse`）、SM100 eager 小工作量偏向 `fa2`、且通过 `_previous_backend_name` 锁定 CUDA-graph backend 防止 replan 切后端破坏已捕获缓冲。
7. **SM90 all-FP8 decode Fail-Closed 包络**：仅在 **`8` q-heads、`512+64`、Page64、uniform `q_len <= 6`、`batch <= 128`、`kv_len <= 262144`、`kv_len >= q_len`** 下命中，且属 all-FP8 确定性算术（与 BF16-Q over dequant-KV 数值算术类别不同）。
8. **关键调试环境变量**：`FLASHINFER_SPECIALIZED_KERNEL_DISABLE`、`FLASHINFER_DISABLE_MLA_DECODE_FP8_PAGED_SM90`、`FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS`（设为 1 会绕过默认准入门控）、`FLASH_MLA_SKIP_REG_SPILL_CHECK=1`（勿盲目打开）。`mla_kv_pack.py` 在 `sm_100a`/`sm_103a` 上区分 12 local heads 的 `specialized` 与 `cake` 路径。

---

## CUDA Fused MoE 与 Grouped GEMM 推理


::: info
对应 Skill：`reason-moe-kernels`（出处：`DeepGEMM@09e7d8e7`、`CUTLASS@fec108a5`、`vllm@537a79f0`、`DeepEP@091d5083` V2.6）。
:::


### 按执行阶段选择 Grouped GEMM 布局

| **布局 / 策略** | **适用阶段** | **核心机制** | **权衡与致命陷阱** |
|-|-|-|-|
| **`MGroupedContiguous`** / **`WithPsumLayout`** | Prefill / Dispatch | 连续紧凑布局，含 `swap_ab` + `UMMA_STEP_N=16` | 绝不可假设与 Masked / KGrouped 共享相同的 padding/zero-fill/output 契约 |
| **`MGroupedMasked`** | Decode（CUDA Graph 极小 batch） | **zero-host-sync**，无需 CPU 读取每专家 token 数 | 每个专家均 pad 到 `max_tokens_per_expert`，**单个热点专家会引发全局算力与显存膨胀** |
| **Blackwell 混合加载（TMA 权重 A + CPASYNC 激活 B）** | SM100 极小 batch Decode（0–16 或 1–4 tokens/expert） | 消除 per-expert TMA descriptor 动态修改开销 | 沿用 per-expert TMA descriptor 更新会直接暴露 descriptor churn 延迟 |
| **`KGroupedContiguous*`** | Backward wgrad | 沿 K 维分组 | 强制要求 in-place **`c is d`** 累加契约 |

- Serving 激活格式必须明确区分：`Standard [num_tokens, hidden]` vs `BatchedExperts [num_experts, max_tokens_per_expert, hidden]`。

### MoE 全链路 3 大易漏瓶颈（经常不在 GEMM 本身）

1. **MoE-Grouped Scaling-Factor（SF）静默转换与越界**

   - 必须严格对齐 per-group 外层 stride（`stride(-3)`）、`psum_layout` gap-skipping、K-grouped `current_sf_k_cumsum`，以及 SM100 Mega-MoE 的 **K-major 输入 SF vs M-major ring-buffer SF** 契约。
   - **陷阱**：传入未转换的 `float32` 或未对齐的 per-group SF，不会报错，但会**静默触发逐次 float32-to-packed-UE8M0 布局转换 kernel** 或静默破坏组边界。
2. **vLLM 模块化 `prepare / experts / finalize` 的 Padding 与 Scratch 上限**

   - `moe_align_block_size` 的最坏 padding 元素数公式：  
   $\text{max\_padded\_tokens} = \text{topk\_ids.numel()} + \text{num\_experts} \times (\text{block\_size} - 1)$
   - SM100/SM120 可通过 `compute_aligned_M_and_alignment` 动态收缩 block alignment 降低 padding 浪费，但须权衡 MMA/multicast 对齐和 GEMM 利用率，且一致传递 `expert_num_tokens_cpu`/`num_groups`。
   - EP 场景下非本 rank token 走 **`-1` masking**；warmup 阶段锁定 `MoEPermuteScratch` 后，若峰值不足会在运行期崩溃。
3. **DeepEP V2.6 的 SM 预算竞争与路由偏斜（Skew）**

   - DeepEP 通信需要占用非零 SM，必须与 grouped GEMM **联合切分 SM 预算**（SM100 2-CTA cluster 还必须保证分配**偶数 SM**）。
   - `get_theoretical_num_sms` 依赖 **balanced-gate 均匀路由假设**，在真实 skewed/group-limited 路由下会失效；持续热点倾斜需靠 aligned EPLB 冗余 + NVLink 权重预取缓解（但同样吃 GEMM SM）。
   - **安全坑**：在 `torch.inference_mode` 下 PyTorch 的 version check 会被绕过，原地修改 `topk_idx` 存在静默安全隐患。
   - **测量边界**：必须测全链路 `quantize → dispatch → align/permute → GEMM 1+2 → unpermute/reduce → combine`，并覆盖 0-token 专家、1-token 专家、EP `-1` 行、最坏 padding 和峰值 scratch。

---

## IO 缩减后的 Attention 次级瓶颈诊断


::: info
对应 Skill：`diagnose-attention-bottlenecks`（出处：FlashAttention v1 `2205.14135v2` / FA2 `2307.08691v1` / FA3 `2407.08608v2`）。
:::


当 FlashAttention 式的融合/tiling 消除了 $N \times N$ score/probability 中间矩阵的 HBM 物化后，**不能只盯着“峰值 FLOP/s 占比低”盲调**，而应按 8 步逐层剥离暴露出来的 5 类次级瓶颈：

1. **标量与特殊函数瓶颈**：matmul 变快后，softmax 归一化与 `exp` 等特殊函数暴露为限速器——不要用纯 GEMM 峰值算力去衡量混合 matmul+softmax，应采用**推迟最终归一化**（保持未归一化 running output）并只为 backward 保存行级 `logsumexp`。
2. **工作量不足与输出所有权**：`batch * heads` 太小时，forward 切分独立 query-row tile 并让单一 owner 写输出（零跨 warp 归约）；**但 backward 的 column-tile 并行共享 `dQ`**，仍需 atomics 或显式归约，绝不可因为 forward 免同步就删去 backward 同步。
3. **Tile 尺寸 vs 寄存器/SMEM 天花板**：加大 tile 虽降 IO 但拉高寄存器和 SMEM，导致 SM residency 下降或 spill。**严禁把论文中的 tile 尺寸、`80-block` 启发式或 `block-size-256` 平台当普适铁律**。
4. **异步流水线与编译器重排**：区分 **inter-warpgroup scheduling** 与 **intra-warpgroup pipelining**，预算环形缓冲和额外 score/probability 缓冲；**必须核查编译后实际生成的指令调度**，不能假设源码顺序会被编译器原样保留。
5. **FP8 布局与精度联合决策**：把 operand/accumulator 布局、transpose/permutation、block scaling 与正交 Q/K 变换的预处理开销全部纳入完整测量边界，且把数值精度测试与性能测试分开验收。


::: info
**关键原则**：每做成一项优化后都要重新分类当前限速资源；不能假定新一代 Attention 在所有 shape 下都通吃旧一代。
:::


---

## 基于 `nsys` 的 Host/CPU 开销定量诊断


::: info
对应 Skill：`host-overhead-profiling`（出处：TensorRT-LLM PyTorch backend NVTX reference, Llama 3.2 1B, TP=2, H200）。
:::


### 核心原则：Exposed vs Hidden

推理步呈 `[inter-step gap] → [_forward_step]` 周期循环。**只有当 GPU 空转等待（Exposed）时，Host 开销才会损伤端到端性能**；与 GPU 执行重叠的 Host prep 是 Hidden 且“免费”的。

- **迭代切分方法**：TP > 1 时按 **AllReduce kernel 分组**（每层确定次数，比 kernel 密度更稳健）；TP = 1 直接按 NVTX `_forward_step` 切分。

### Detection 6 项定量判定指标

| **指标** | **含义** | **告警阈值** | **阶段修正 / 说明** |
|-|-|-|-|
| **M1** | GPU idle ratio | `> 0.30` | **Generation 阶段收紧至 `> 0.15`**（因启用 CUDA Graph replay） |
| **M2** | Launch overhead ratio | `> 0.10` | Kernel 启动间隙占比 |
| **M3a** | Host prep exposed ratio | `> 0.50` | Host prep 暴露比例 |
| **M3b** | Host prep perf impact | **`> 0.05`** | 暴露 prep 导致的实际吞吐损耗 |
| **M3c** | Host prep idle attribution | **`> 0.50`** | Host prep 是否是 GPU 空闲的主因 |
| **M4** | GPU utilization | `< 0.60` | **Generation 阶段收紧至 `< 0.80`** |
| **M5** | NCCL ratio（混杂项提示） | `> 0.20` | 识别多卡通信混淆因素 |

- **确诊铁律**：必须 **`M3b > 0.05` AND `M3c > 0.50` 同时满足**才确诊为 Host prep 瓶颈。
- **总体裁决规则**：`aggregate == YES || context == YES || generation == YES` → `YES`；**分阶段分析只能抬升（elevate）而绝不能降级（demote）总判定**（防止大量 generation 步把 context-only 50% GPU idle 稀释掉）。
- **后续分流**：YES → 导出 sqlite 按 NVTX 绝对时间差（µs/step）排序，交由 `host-overhead-optimization`（`line_profiler`）；NO → 转 `ncu` 做 kernel-level **SOL%** 分析。

### 4 类高频 Host 回归模式与 `nsys` 解析避坑

- **4 类高频回归参考（TRT-LLM v1.1 vs main）**：

  1. **Fetch & Validate 重构**：`_fetch_new_requests` 从 36 µs 暴涨至 270 µs/step（+643%），TP 新增 `broadcast_requests` \~250 µs/step。
  2. **Kernel Launch 次数暴涨**：每步 `cudaLaunchKernel` 增加 3–5×（如 6.2 → 21.9, +253%）但 GPU 总时间不变——通常是算子融合退化或 CUDA Graph 捕获丢失。
  3. **新增记账开销**：`_write_finish_reasons`（120–200 µs）、`prepare_resources`（192 → 349 µs, +81%）、`_update_requests`（413 → 723 µs）。
  4. **Context-only 瓶颈**：聚合指标看起来正常，但 context 步 GPU idle 高达 50%。
- **解析 `nsys` SQLite 的 4 大 Pitfalls**：

  1. NVTX 表的 `textId` 是整数，必须 join `StringIds` 表才可读；
  2. TP 多 rank 会重复上报 NVTX 事件，需在 **100 µs 窗口**内分组去重；
  3. 多 rank 重叠会导致 `next_start - prev_end < 0`（负 inter-step gap），合并区间必须取**最大重叠结束时间**；
  4. 必须过滤 warmup / JIT / loading 且只在同 batch、同 context/gen 比例的稳态下对比 **per-step 均值**（不能比整段 trace 总和）。

---

## 份底层 CUDA 依赖契约速查（升级与调试必检）

| **依赖组件** | **关键源码契约** | **最高频致命坑** |
|-|-|-|
| **FlashAttention** (`Dao-AILab/flash-attention@1fc02211`) | FA2 覆盖 Ampere/Ada/Hopper；**FA3 (beta)** 要求 H100/H800 + CUDA ≥ 12.3，仅支持 FP16/BF16 fwd+bwd 与 **FP8 fwd（无 FP8 bwd）**，导入 `flash_attn_3`；**FA4 (CuTeDSL)** 面向 Hopper/Blackwell，走 `flash-attn-4` / `flash_attn.cute` | `import` 成功 ≠ 目标代际实际被选中或保证精度/速度；升级共享依赖必须审计实际 dispatch 到的代际 |
| **FlashInfer Paged Decode** (`flashinfer@3637083a`) | Plan 与 Execute 分离，`BatchDecodeWithPagedKVCacheWrapper` 通过 **`resolved_backend`** 暴露真实选中后端；cuDNN planner 要求 Q/KV/out 同为 FP16/BF16、**拒绝正 logits soft caps 与内部位置编码**，且 **CUDA Graph 下自动建的 block table 不可扩容** | 传 `backend=auto` ≠ 冻结实现（会随 SM100/SM103、cuDNN frontend 版本和 shape 静默漂移）；Graph 必须使用调用方持有的稳定最大尺寸 buffer |
| **PyTorch `torch.compile` & CUDAGraph Trees** (`pytorch@f15b4768`) | 区分 **compile guards**、**capture shapes** 与 **tensor lifetime** 三类约束；CUDAGraph Trees 按张量存活期共享内存池；用 `TORCH_LOGS=recompiles` 追因 | **对 eager input 的原地修改会静默导致 graph capture 被跳过（skipped）**；Python 标量（如 `float`）也会触发重编译；`dynamic=True` 不保证单次编译或必然捕获成功 |
| **Triton 带宽融合** (`triton@4eda6cc9`) | 以片上寄存器/SMEM 换取消除中间 DRAM 读写；masked 归约按 2 的幂次 padding（无效列置 $-\infty$）；launch geometry 依赖编译后真实 reg/SMEM 占用；**`tl.exp` 是近似实现** | 盲目融合导致寄存器/SMEM 压力过大拉垮 occupancy 反而变慢；必须扫描“略低于、等于、略高于 2 的幂次”三种宽度并验证 `tl.exp` 数值误差 |
