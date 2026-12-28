---
title: "从 PyTorch 到手写 GPU 内核：Dispatcher、CUDA Graph、Triton 算子与 CuTe-DSL Skinny GEMM"
date: 2026-12-28
summary: "厘清 PyTorch C++ Dispatcher 到内置 CUDA 核与定制 Kernel 的执行分层，系统总结 CUDA Graph 静态缓冲预分配、图内零同步查表与捕获尺寸陷阱，给出 Triton SPMD 三大高频算子模板，并结合 vLLM PR #73269 拆解 CuTe-DSL Skinny GEMM 的 SM89 适配与负优化取舍。"
tags:
  - "PyTorch"
  - "CUDA Graph"
  - "Triton"
  - "CuTe-DSL"
  - "Skinny GEMM"
  - "vLLM"
featured: false
order: 11
---

# 从 PyTorch 到手写 GPU 内核：Dispatcher、CUDA Graph、Triton 算子与 CuTe-DSL Skinny GEMM

> **核心主线**：大模型推理优化在工程上横跨三层抽象——高层 Python 框架调度（PyTorch Dispatcher 与 CUDA Graph）、中层块级编程（Triton 融合算子）与底层硬件指令定制（CuTe-DSL / CUDA C++）。本文结合单卡 RTX 4090（SM89）上的 vLLM 投机解码优化与上游 **PR `#73269`** 实践，厘清每一层的执行边界、热路径约束与性能取舍。

::: info 核心认知纠偏与符号约定
- **并非只有写在 `@triton.jit` 里的代码才跑在 GPU 上**：在 PyTorch 中，Python 层仅仅是运行在主机 CPU 上的**异步指令下发器**。只要输入张量位于 `cuda` 设备上，调用 `a @ b`、`torch.index_select`、`index_copy_` 等标准接口都会经由 C++ Dispatcher 直接下发至官方预编译的 CUDA C++ 内核，在 GPU 上异步执行。
- **统一维度符号 `M = num_tokens`**：在 vLLM 连续批处理（Continuous Batching）中，同一推理步内所有活跃请求的 token 会被拍扁拼成一个 `[M, hidden_size]` 的二维矩阵：
  - 未开启投机解码（`off`）时，每请求每步处理 1 个 token，即 $M = C \times 1$（$C$ 为并发请求数）；
  - 开启 MTP 投机解码（草稿步数 $K_{\text{spec} }$，上下文明确时简记为 `K`）时，Target 模型单步并行验证 $M = C \times (K + 1)$ 个 token——例如单并发 `K=3` 时 `M=4`，单并发 `K=6` 时 `M=7`，4 并发 `K=3` 时 `M=16`；而串行自回归的 Draft 阶段在单并发下每次仅预测 1 个新词，始终为 `M=1`。
  - 在矩阵乘法 $C[M, N] = A[M, K] \cdot B[N, K]^T$ 中，$N$ 表示输出通道列数，$K$ 表示沿点积规约消去的内积维度。
:::

---

## 一、PyTorch 到 GPU 的执行分层：Dispatcher 与定制 Kernel 边界

理解推理性能归因的第一步，是把「Python 代码逻辑」与「GPU 实际执行的 SASS 机器码」解耦。一次普通的 `torch.xxx` 调用在底层经历三段链路：Python 前端将调用封装为 ATen C++ 调用并异步入队 CUDA Stream → **PyTorch C++ Dispatcher** 检查张量 `device == "cuda"`、数据类型与算子 `DispatchKey` → 路由至最终的 GPU 内核。

![PyTorch GPU 分层执行链路、定制内核边界与 CUDA Graph 同步红线](/images/pytorch-cuda-graph-triton-skinny-gemm/pytorch-gpu-dispatch-graph.svg)

### 1. 两类 GPU 内核的真实分工

| 路由分支 | 典型代表算子与底层实现 | 适用形态与性能特征 | 工程选型原则 |
| :--- | :--- | :--- | :--- |
| **① 官方内置 CUDA C++ 核** | `a @ b` / `F.linear` → **cuBLAS / CUTLASS**<br/>`torch.index_select` → **`indexSelectSmallIndex`**<br/>`a + b` / `index_copy_` → **Elementwise 核** | 单步标准算子或大 `M` 常规矩阵乘，官方库已针对常见形状与内存合并做了深度调优 | **默认优先复用**；当单核耗时已触及微秒级启动底线时，重写无收益 |
| **② 手写定制 GPU 核** | **Triton**（`@triton.jit` 融合 Softmax / RMSNorm）<br/>**CuTe-DSL**（`_skinny_gemm.py` 极瘦矩阵）<br/>**CUDA C++**（`MarlinNvFp4LinearKernel`） | 解决多步访存密集算子的中间落盘，或补齐通用库在极端小形状 / 特殊低比特解包上的硬件利用率短板 | **仅在两类明确收益点介入**：① 多步访存融合；② 通用库极端形状低效 |

### 2. 何时必须手写 Kernel，何时直接复用内置算子？

以单卡 RTX 4090 上优化 Qwen4-35B-A3B-FP8 原生 MTP 解码为例，两个典型算子恰好划出了这条边界：

1. **必须引入定制核的典型场景**：
   - **多步访存密集融合（Kernel Fusion）**：普通 PyTorch 拆分的 `max → sub → exp → sum → div` 或 `SiLU(gate) * up + 动态分块量化`，每步都要把中间张量写回片外 HBM/GDDR 再重新读入。融合进单个 Triton / CUDA 核后，中间结果全程驻留片上寄存器与 SRAM，DRAM 访存次数成倍下降。
   - **通用库在极端形状上严重低效**：在单并发 `K=3` 投机验证（`M=4`）下，主干中大量未量化 BF16 小投影（如 `in_proj_ba`，形状 `N=64, K=2048`）落入通用 cuBLAS / 旧架构回退核时，SM 利用率严重不足且触发冗余开销，有效带宽仅 **`~23 GB/s`**（约 RTX 4090 物理上限的 `2.4%`）；切换定制 CuTe-DSL Skinny GEMM 后单次耗时从 `11.32 µs` 骤降至 **`1.58 µs`**（`7.17×`）。
2. **直接复用内置 CUDA 核的反例**：
   - 将 Draft 词表从 248K 裁剪至 128K 后，Greedy 路径需要把紧凑词表下标翻译回原 248K 真实 token ID。这一步仅调用一行 `torch.index_select(table, 0, draft_idx)`，PyTorch Dispatcher 直接路由至内置 CUDA C++ 内核 `indexSelectSmallIndex`。
   - 实测 Formal Trace 显示，该内置核单次执行仅 **`1.47 µs`**（单步 3 次合计 `4.4 µs`，占整步耗时 `0.038%`），已经触及 GPU 核函数启动延迟底线，完全不需要手写 Triton 替代。

---

## 二、CUDA Graph 工程落地与四大热路径约束

在单并发 Decode 等小延迟负载中，如果每个算子都由 Python 逐一发射，CPU 侧的框架调度开销会形成明显的 GPU 空闲气泡。**CUDA Graph** 将整段异步 GPU 核序列捕获为一张静态 DAG，推理热路径只需主机发射一次 Graph Replay，即可将 RTX 4090 上的 GPU 忙碌占比推高至 **`98.4%`**。

然而，CUDA Graph 的低延迟红利高度依赖「图内执行形态完全静态」的契约。在实际改造 vLLM 投机解码热路径（`vllm/v1/worker/gpu/spec_decode/speculator.py`）时，必须严守以下四项工程约束。

### 1. 静态显存指针预分配（模型加载期固化地址）

CUDA Graph 在捕获阶段会把每个内核读写的**显存地址指针直接固化进录制图**。如果在每步采样热路径中临时新建张量，不仅可能触发捕获报错，还会因地址变化破坏重放语义。因此，短词表映射表与全词表散射缓冲必须在 `load_model` 启动阶段一次性分配在连续的固定 GPU 显存上：

```python
# 模型加载阶段（load_model）：一次性固化静态 GPU 显存地址，供 CUDA Graph 复用
self._draft_shortlist_ids = shortlist_ids.to(
    device=self.device, dtype=torch.int64
).contiguous()

# 仅在开启概率采样（use_draft_logits）时，预分配全填 -inf 的完整词表缓冲
if self.use_draft_logits:
    self._draft_scatter_buf = torch.full(
        (self.max_num_reqs, self.vocab_size),  # 例如 (max_reqs, 248320)
        float("-inf"),
        dtype=dtype,
        device=self.device,
    )
```

### 2. 图内零同步操作与 CPU-GPU 同步打断红线

只要全部操作都作用在 GPU 张量上且输出形状静态确定，Greedy 重映射与概率采样散射均可 100% 留在 CUDA Graph 内执行：

```python
# 采样热路径（sample_draft）：logits 形状为紧凑的 [B, 131072]
if draft_logits is not None:
    # 路径 A（temperature > 0）：将 128K logits 填回 248K 静态缓冲，供下游拒绝采样计算残差分布
    if self._draft_shortlist_ids is not None:
        buf = self._draft_scatter_buf[: logits.shape[0]]
        buf.index_copy_(1, self._draft_shortlist_ids, logits.to(buf.dtype))
        logits = buf
    sampled = gumbel_sample(logits, ..., logits_cache=draft_logits.values, ...)
else:
    # 路径 B（Greedy，temperature == 0）：不展开回 248K，先在紧凑维度 argmax 再图内查表映射
    sampled = greedy_argmax(logits)
    if self._draft_shortlist_ids is not None:
        sampled = torch.index_select(self._draft_shortlist_ids, 0, sampled)
```

这里选用 `torch.index_select(table, 0, sampled)` 而非把索引拉回主机查 Python 字典，核心原因就是避免任何主机同步；同时相较于隐式花式索引，显式 `index_select` 语义明确、固定走轻量静态形状 CUDA 核，100% 安全入图。

热路径开发中，以下四类操作属于**绝对不可触碰的 CPU-GPU 同步红线**：

| 违规操作类型 | 典型代码写法 | 底层破坏机制 |
| :--- | :--- | :--- |
| **主机取标量 / 同步回拷** | `.item()`、`.tolist()`、`.cpu()`、`print(gpu_tensor)` | 强迫 CPU 线程阻塞等待 GPU 流排空，直接打断 CUDA Graph 捕获 |
| **依赖 GPU 数值的 Python 控制流** | `if gpu_tensor > 0:`、`while (done == 0).any():` | CPU 必须读回 GPU 计算结果才能决定分支走向，图结构无法静态固化 |
| **数据依赖的动态输出形状** | `torch.nonzero(mask)`、`x[x > 0]` | 输出元素数随运行时数值变化，无法在捕获期确定静态显存大小 |
| **热路径动态显存分配** | 每步新建临时查表张量或反复扩容缓冲区 | 显存指针在重放间漂移或触发内存池分配器变更 |

### 3. 静态 `-inf` 缓冲复用机制与失效边界

细看上面路径 A 的三行散射代码会发现一个细节：`_draft_scatter_buf` 仅在启动时填充过一次 `-inf`，每步解码均直接原地 `index_copy_` 覆盖，**从未在调用前执行 `buf.fill_(-inf)` 清空**。

以 5 词总词表为例，假设静态短词表列集固定为 `[0, 2, 4]`：
- 初始缓冲为 `[-inf, -inf, -inf, -inf, -inf]`；
- 第 1 步写入后变为 `[1.2, -inf, 0.5, -inf, 3.1]`；
- 第 2 步仍然覆写完全相同的 `0, 2, 4` 号列，变为 `[0.8, -inf, 2.4, -inf, -0.3]`。

由于被裁剪的 OOV 列（1、3 号位）从未被触碰，其值永久保持 `-inf`（经 `softmax(-inf)` 严格得概率 `0.0`，下游拒绝采样残差分布 $\max(0, p - q)$ 据此 100% 救回表外词），从而省掉了每步对整张 `[max_reqs, 248320]` 大缓冲做全量显存写清零的带宽开销。

但这项优化有两条**严格失效边界**：
1. **升级为动态短词表**：若第 1 步选 `[0, 2, 4]`、第 2 步切换为 `[0, 1, 3]`，未清空的 `2, 4` 号旧分数将残留为「幽灵词」，污染本轮概率分布；
2. **下游算子原地修改缓冲**：若消费 `logits` 的下游核函数对 `buf` 的 `-inf` 列做了 in-place 改写，下一轮静态不变式立即失效。

### 4. 捕获尺寸对齐与静默回退陷阱（`K=6` 补齐 `M=7` 实战）

vLLM 会预先按一组离散 token 批次大小（Capture Sizes）分别录制多张 CUDA Graph。当投机步数从 `K=3` 扩展到 `K=6` 后，单并发 Target 验证输入变为 `M = K + 1 = 7`，引擎自动生成的捕获尺寸集合也变为 `[1, 2, 4, 7, 8]`。

此时极易踩中一个隐蔽的**静默回退陷阱**：如果底层的 Skinny GEMM 调优配置表只覆盖了 `M ∈ {1, 2, 3, 4, 6, 8, 12, 16}` 而漏掉了 `M=7`，系统在录制 `M=7` 这张 CUDA Graph 时不会报错，而是**悄悄触发 fallback 分支，把慢速通用 `F.linear` 永久录进了 `M=7` 的计算图里**！由于数值完全正确，常规精度测试全部绿灯，极难察觉。

在为 7 个目标形状补齐 `M=7` 的 SM89 计划表后，128K `K=6` 单步平均耗时由 **`15.166 ms` 降至 `14.774 ms`**（单步直接省下 **`0.39 ms`**）。为从根源杜绝路由配置写错导致的静默回退，在 PR `#73269` 的单元测试（`test_bf16_skinny_gemm.py`）中应当采用「回退埋雷」写法：

```python
assert qwen4_exp_gemm._runtime_ok(x, weight, config)
# 显式拦截 F.linear：一旦路由表未命中而悄悄回退至 cuBLAS，测试立刻失败
monkeypatch.setattr(
    torch.nn.functional,
    "linear",
    lambda *args, **kwargs: pytest.fail("unexpected F.linear fallback"),
)
output = qwen4_exp_gemm._qwen4_exp_low_latency_gemm(x, weight)
```

---

## 三、Triton SPMD 四步范式与三大高频算子模板

当性能剖析定位到需要**多步访存融合**或**自定义轻量规约**时，Triton 是生产中最平衡的开发层。Triton 采用 **SPMD（Single Program, Multiple Data，单程序多数据）** 编程模型：每个 Program Instance（对应 GPU 上的一个线程块逻辑单元）运行同一份 `@triton.jit` 函数，通过领工号决定各自负责的数据分片。

绝大多数内存密集型 Triton 内核都遵循固定的**四步骨架**：
1. **领工号**：`pid = tl.program_id(0)` 确定当前块处理的行、列或分片索引；
2. **算偏移与越界掩码**：`offs = tl.arange(0, BLOCK_SIZE)`，`mask = offs < N`（Triton 强制要求 `BLOCK_SIZE` 为 **2 的幂次**，宿主机启动前通过 `triton.next_power_of_2(N)` 向上对齐）；
3. **加载进片上 SRAM 并转 FP32 计算**：`x = tl.load(ptr + offs, mask=mask, other=...)`，规约与非线性运算统一升至 `tl.float32` 防止半精度溢出与累加误差；
4. **按掩码写回 DRAM**：`tl.store(out_ptr + offs, y, mask=mask)`，确保越界槽位不污染相邻显存。

### 1. 模板一：Fused Row-wise Softmax（单核一次读写 DRAM）

普通 PyTorch 拆步执行 Softmax 会产生多次整行张量的 DRAM 读写往返；融合核让每个 Program 负责 1 行（`grid = (M,)`），一次加载整行进片上 SRAM 完成全部数值稳定计算后再写回一次 DRAM：

```python
import torch
import triton
import triton.language as tl

@triton.jit
def _fused_softmax_kernel(
    x_ptr, out_ptr, x_row_stride, out_row_stride, n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)                                # 1. 领取行号
    col_offs = tl.arange(0, BLOCK_SIZE)                       # 2. 2 的幂次列偏移
    mask = col_offs < n_cols                                  #    防越界掩码

    # 3. 整行读入片上 SRAM 并转 FP32；越界位置必须填 -inf
    x_ptrs = x_ptr + row_idx * x_row_stride + col_offs
    row = tl.load(x_ptrs, mask=mask, other=-float("inf")).to(tl.float32)

    # Safe Softmax：先减去行最大值防 exp 上溢
    row_minus_max = row - tl.max(row, axis=0)
    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis=0)
    out = numerator / denominator

    # 4. 仅将有效列写回 DRAM
    out_ptrs = out_ptr + row_idx * out_row_stride + col_offs
    tl.store(out_ptrs, out, mask=mask)


def fused_softmax(x: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = x.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)               # 强制向上对齐至 2 的幂次
    out = torch.empty_like(x)
    _fused_softmax_kernel[(n_rows,)](
        x, out, x.stride(0), out.stride(0), n_cols, BLOCK_SIZE=BLOCK_SIZE
    )
    return out
```

> 当单行长度超出片上 SRAM 容纳上限（例如长上下文注意力得分矩阵或超大词表 logits）时，不能用单个 `BLOCK_SIZE` 一次装下整行，需切分为多块并采用 **Online Softmax** 滚动维护局部最大值与指数分母（具体推导见 [GPU 架构与 FlashAttention 全景](/notes/inference/gpu-arch-gemm-flashattention)）。

### 2. 模板二：Fused RMSNorm（`tl.rsqrt` 与真实列数分母）

RMSNorm 的定义为 $y = \frac{x}{\sqrt{\frac{1}{N}\sum_{i=1}^N x_i^2 + \epsilon} } \cdot \gamma$。融合实现同样采用每 Program 处理一行（`grid = (M,)`）：

```python
@triton.jit
def _fused_rmsnorm_kernel(
    x_ptr, w_ptr, out_ptr, x_row_stride, out_row_stride, n_cols, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    col_offs = tl.arange(0, BLOCK_SIZE)
    mask = col_offs < n_cols

    # 越界位置必须填 0.0（绝不能填 -inf）
    x = tl.load(x_ptr + row_idx * x_row_stride + col_offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + col_offs, mask=mask, other=0.0).to(tl.float32)

    # 关键防坑：分母必须除以真实有效列数 n_cols，而非向上取幂的 BLOCK_SIZE
    mean_sq = tl.sum(x * x, axis=0) / n_cols
    rrms = tl.rsqrt(mean_sq + eps)                            # 硬件快速倒数平方根 1 / sqrt(...)
    out = x * rrms * w

    tl.store(out_ptr + row_idx * out_row_stride + col_offs, out, mask=mask)


def fused_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    n_rows, n_cols = x.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    out = torch.empty_like(x)
    _fused_rmsnorm_kernel[(n_rows,)](
        x, weight, out, x.stride(0), out.stride(0), n_cols, eps, BLOCK_SIZE=BLOCK_SIZE
    )
    return out
```

底层实现需盯紧两个细节：① 直接调用 `tl.rsqrt` 映射硬件特殊函数指令，避免先算 `sqrt` 再做昂贵浮点除法；② 求均方时**必须除以真实 `n_cols`**——若误除以 `BLOCK_SIZE`，尾部补 `0.0` 的无效通道会拉低 `mean_sq`，导致整体缩放系数系统性偏大。

### 3. 模板三：Skinny GEMV（沿 `N` 细切铺满 SM + 块内 `K`-Tiling 免 Split-K）

针对 Decode 阶段单 token 矩阵向量乘 $y[1, N] = x[1, K] \cdot W[N, K]^T$，启动网格沿输出维度 `N` 切分为 `grid = (triton.cdiv(N, BLOCK_N),)` 充分铺满全部 SM，每个 Block 内部沿归约维 `K` 分块循环并在片上 FP32 累加器中规约：

```python
@triton.jit
def _skinny_gemv_kernel(
    x_ptr, w_ptr, out_ptr, N, K, stride_wn, stride_wk,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)                                  # 1. 沿输出列 N 切分，铺满全卡 SM
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)              # 片上 FP32 累加器

    # 2. 沿规约维 K 分块循环累加，全程片上规约，免去 Split-K 中间结果写回 DRAM
    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        x_tile = tl.load(x_ptr + offs_k, mask=offs_k < K, other=0.0).to(tl.float32)

        w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
        w_mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)
        w_tile = tl.load(w_ptrs, mask=w_mask, other=0.0).to(tl.float32)

        acc += tl.sum(w_tile * x_tile[None, :], axis=1)       # 广播相乘后沿 K 维规约

    tl.store(out_ptr + offs_n, acc, mask=offs_n < N)


def skinny_gemv(x: torch.Tensor, weight: torch.Tensor, block_n: int = 32, block_k: int = 128) -> torch.Tensor:
    # x: [K], weight: [N, K] -> out: [N]
    N, K = weight.shape
    out = torch.empty((N,), device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(N, block_n),)                         # 沿输出维 N 铺满 SM
    _skinny_gemv_kernel[grid](
        x, weight, out, N, K, weight.stride(0), weight.stride(1),
        BLOCK_N=block_n, BLOCK_K=block_k,
    )
    return out
```

### 4. 关键语义对比：`other=-float("inf")` vs `other=0.0`

`tl.load(..., mask=mask, other=...)` 中越界填充值 `other` 的选取必须严格匹配算子的数学恒等元（Identity Element），混用会直接触发静默数值错误或 `NaN` 爆炸：

| 算子类型 | 正确 `other` 值 | 正确数学语义 | 填错后的灾难后果 |
| :--- | :---: | :--- | :--- |
| **Fused Softmax** | **`-float("inf")`** | $-\infty$ 是 `max` 运算的恒等元，且 $e^{-\infty} = 0$ 是求和分母的加法零元 | 若误填 `0.0`：① 当有效输入全为负数时，行最大值被强行篡改为 `0.0`；② 每个越界槽位都会在分母多加一个 $e^0 = 1$，概率和严重失真 |
| **Fused RMSNorm / Skinny GEMV** | **`0.0`** | $0^2 = 0$ 与 $0 \times x = 0$ 均为累加求和的加法零元，不污染 `sum(x*x)` 或点积累加器 `acc` | 若误填 `-float("inf")`：平方后立刻变成 $+\infty$，或与 `0` 相乘产生 `NaN`，整行输出彻底污染 |

---

## 四、CuTe-DSL Skinny GEMM 深度剖析（vLLM PR `#73269` 实战）

在 RTX 4090（SM89）部署 Qwen4-35B-A3B-FP8 时，主干中存在大量未量化 BF16 小线性投影（如 `in_proj_ba`、`out_proj`、`in_proj_qkvz`、`hc_up`/`hc_down` 等）。在单并发投机验证（`M=4` 或 `M=7`）下，这类矩阵呈极端窄长形态。vLLM 上游已合入的 **PR `#73269`** 正是补齐了 SM89（`TP=1`）下的 **CuTe-DSL Skinny GEMM** 调优计划表与防回退单测（在社区先合入 `#73057` 解决 `SM < 90` 底层兼容后，该 PR 精简为 `low_latency_gemm.py` 与 `test_bf16_skinny_gemm.py` 两文件合入主干）。

### 1. `SkinnyGemmConfig` 五大核心参数与硬件几何约束

以提速幅度最高的 `in_proj_ba`（`N=64, K=2048`）在 `M=4`（单并发 `K=3` 验证）下的调优配置为例，该配置相对原生 cuBLAS 提速 **`6.27×–7.17×`**（`11.32 µs → 1.58 µs`），而更大形状如 `out_proj (2048, 4096)` 与 `in_proj_qkvz (12288, 2048)` 分别将有效带宽推高至 **`874 GB/s`** 与 **`922 GB/s`**（逼近 RTX 4090 的 `1,008 GB/s` 物理带宽上限）：

```python
# 形状 (N=64, K=2048)，M=4（K=3 投机验证单并发 batch）
4: SkinnyGemmConfig(
    num_rows=4,          # ① M=4：单次并行处理 4 个 token
    block_size=128,      # ② 每线程块 128 线程（4 个 Warp，NVIDIA 固定 32 线程/Warp）
    outputs_per_block=1, # ③ 每 Block 仅负责 1 个输出列（N 维切 64 / 1 = 64 块，铺满 SM）
    vector_width=8,      # ④ 每线程单次向量加载 8 个 BF16（16 字节 = 128-bit 总线对齐）
    static_k=2048,       # ⑤ 编译期固化 K=2048 展开循环，并预取前 2 个 K-tile
)
```

上述参数必须严格满足三条硬件几何整除约束：
1. **`block_size % 32 == 0`**：线程块规模必须是硬件 Warp 宽度（32 线程）的整数倍；
2. **`n % outputs_per_block == 0`**：输出列 `N` 必须能被均匀分配给所有 Block，消除尾部负载均衡缺口；
3. **`k % (block_size * vector_width) == 0`**：单个 K-tile 跨度为 `k_tile = block_size × vector_width`（上例为 `128 × 8 = 1024`）。128 个线程一轮协同吞掉 1024 个元素，仅需 2 轮即可扫完整个 `K=2048`，全程在块内寄存器与片上 Shared Memory 完成规约，彻底免除 Split-K 写回片外 DRAM 的二次核启动开销。

::: warning RTX 4090 72 MB L2 Cache 与 `static_k` 微基准陷阱
`static_k` 参数在底层内核中会将前 2 个 K-tile 标记为 `LoadCacheMode.ALWAYS`（优先常驻 L2 缓存提示）。由于 RTX 4090 配备高达 **72 MB** 的超大 L2 Cache，中小矩阵权重极易在微基准循环中全程命中 L2，测出高达 `1,200 GB/s`（超过 `1,008 GB/s` GDDR6X 物理峰值）的虚假提速。严谨的调优基准必须在每次计时迭代前，使用远超 L2 容量的独立只读缓冲区（如 **160 MB 只读 `sum()`**）显式冲刷 L2，并最终以端到端解码延迟验收。
:::

### 2. Triton vs CuTe-DSL 的抽象定位差异

对比第三节的 Triton Skinny GEMV 与 PR `#73269` 的 CuTe-DSL `_skinny_gemm.py`，二者的**高层并行策略完全一致**——均是沿输出 `N` 维细粒度切分铺满 SM，并在块内沿 `K` 维循环做片上 FP32 累加避免 Split-K。二者的本质差异落在**对底层硬件指令与访存行为的掌控粒度**：

| 对比维度 | Triton (`@triton.jit`) | CuTe-DSL (`_skinny_gemm.py`) |
| :--- | :--- | :--- |
| **抽象层级** | Block / Tile 级声明式张量编程，编译器自动推理线程映射与 SMEM 布局 | 贴近 PTX 与 CUTLASS Layout 代数，显式编排线程、Warp 与内存事务 |
| **关键控制能力** | 依赖编译器启发式决定向量化宽度与缓存提示，极小矩阵偶发次优指令 | 直接指定 **`vector_width=8`（128-bit 向量加载）**、**`static_k` 缓存策略（`LoadCacheMode.ALWAYS`）** 与 **Warp 级 Shared Memory 规约写回** |
| **开发成本与最佳定位** | 代码简洁、迭代极快；最适合多步访存融合算子（Softmax / RMSNorm / 逐元素融合） | 门槛较高且需关注架构指令差异；最适合在 `M=1..16` 等极端形状上榨干最后几个微秒的带宽极限 |

### 3. SM90 `elect.sync` → SM89 `lane_idx() == 0` 跨代回退契约

在 `_skinny_gemm.py` 的块内规约尾部，4 个 Warp（128 线程）各自完成 Warp 内规约后，每个 Warp 只需选派 **1 个代表线程** 将部分和写入片上共享内存 `partials[mi, ni, warp_idx]`，随后经栅栏同步交由 0 号线程汇总并写回 DRAM：

```python
if const_expr(self.use_elect_one):     # SM90+ (Hopper/Blackwell) 专属 PTX 指令 elect.sync
    with cute.arch.elect_one():
        partials[mi, ni, warp_idx] = acc[mi, ni]
else:                                  # SM89 (RTX 4090) / SM80 回退：固定由 0 号 lane 写入
    if cute.arch.lane_idx() == 0:
        partials[mi, ni, warp_idx] = acc[mi, ni]

cute.arch.sync_threads()               # CTA 栅栏：等待 4 个 Warp 全部写完片上 Shared Memory
if tidx == 0: ...                      # Block 内 0 号线程汇总各 Warp 部分和并写回全局显存
```

RTX 4090（SM89）硬件指令集不包含 Hopper 引入的 `elect.sync`，直接编译会触发架构不兼容错误，因此必须在 `SM < 90` 路径上回退至 `lane_idx() == 0`。

但必须明确一个关键底层契约：**`elect_one()` 与 `lane_idx() == 0` 并非无条件等价！**
- `elect.sync` 的硬件语义是从 **当前活跃线程掩码（Active Mask）** 中动态选出 1 个代表线程；即便此前发生分支发散导致 0 号线程未进入分支，它仍能安全选出其他活跃线程执行单写者任务；
- 而 `lane_idx() == 0` 写死了由 0 号通道执行。若上游存在条件分支导致 0 号线程处于非活跃态，该写回语句将被直接跳过，造成部分和丢失的静默错误。
- 在 `_skinny_gemm.py` 的这段归约路径中，上游不存在分支发散，整个线程块的所有 Warp 全员活跃，因此 `lane 0` 必然在场，能够零性能开销地安全满足单写者契约。

### 4. 负优化复盘：为何主动将 `shared_expert` 排除在计划表之外？

在微基准（Microbenchmark）测速中，`shared_expert` 的线性投影换用 Skinny GEMM 后单算子耗时快了超过 2 倍；但在端到端单因素消融中，开启 `shared_expert` 替换反而导致整步解码变慢了 **`+77 µs/step`**（单步耗时从 **`14.316 ms` 退化至 `14.393 ms`**）。

拆解时间轴 Trace 后根因十分清晰：
1. **辅助流已被主路完全掩盖**：在 Qwen4 的 MoE 层执行拓扑中，`shared_expert` 本就运行在**并行辅助 CUDA Stream** 上，其完整执行时间被主路并行执行的路由专家内核 `fused_moe_kernel`（单层约 `84.7 µs`）完全掩盖，原本**不在端到端关键路径上**；
2. **细粒度 Block 反向争抢关键路径资源**：将 `shared_expert` 替换为 Skinny GEMM 后，为了在独立测速时榨干带宽，该核函数会发射大量细粒度线程块（横跨全卡 SM），结果与同时运行在主路上的 `fused_moe_kernel` 激烈争抢 **SM 驻留资源与显存带宽**，拖慢了真正决定墙钟时间的主路 MoE 执行。

因此，在最终合入上游的 SM89 计划表中果断剔除了 `shared_expert`。这一负结果再次印证了 GPU 系统优化的底层铁律：**单算子微基准提速不等于端到端收益**；在存在多流并发重叠的推理引擎中，针对非关键路径的激进铺满 SM 优化极易触发跨流资源争用，一切算子替换都必须以端到端墙钟回归作为唯一准绳。

---

## 延伸阅读

- [NVIDIA GPU 架构演进、Tensor Core 矩阵乘指令与 FlashAttention 协同优化全景](/notes/inference/gpu-arch-gemm-flashattention)
- [GPU 推理代码审查与性能防坑清单](/notes/profiling/gpu-inference-code-review-checklist)
- [Qwen4-35B-A3B-FP8 原生 MTP 投机解码单卡推理优化（vLLM PR #73269）](/projects/qwen4-mtp-vllm-sm89)
