---
title: "NVIDIA GPU 架构演进、Tensor Core 矩阵乘指令与 FlashAttention 协同优化全景"
date: 2026-12-27
summary: "从执行模型与存储层级出发，系统梳理 Ampere (SM80)、Ada (SM89)、Hopper (SM90) 与 Blackwell (SM100/SM120) 四代架构断代，对比 MMA/WGMMA/tcgen05.mma 指令演进，并给出 FlashAttention 1–4 数学推导、PyTorch/Triton 代码与跨代迁移工程复盘。"
tags:
  - "GPU架构"
  - "Tensor Core"
  - "WGMMA"
  - "FlashAttention"
  - "CUDA"
  - "推理优化"
featured: false
order: 7
---

# NVIDIA GPU 架构演进、Tensor Core 矩阵乘指令与 FlashAttention 协同优化全景

> **核心主线**：现代大模型推理与训练算子的性能优化，本质上是**算法访存形态**与**GPU 微架构特性**的协同演化。本文沿「片上存储与执行底座 → 四代 NVIDIA GPU 架构断代 → 三代 Tensor Core 矩阵乘指令 → FlashAttention 1–4 演进与代码实现 → 跨代迁移工程复盘」五个层面做系统化梳理。

::: info 术语规范说明
- **WGMMA**：全称 **Warp-Group Matrix Multiply-Accumulate**，Hopper（SM90）引入的 4-Warp（128 线程）异步矩阵乘累加指令（PTX 记为 `wgmma.mma_async`）。
- **UMMA / `tcgen05.mma`**：Blackwell（SM100）引入的第 5 代 Tensor Core 统一异步矩阵指令，支持单线程发射与专用张量内存 TMEM。
:::

---

## 一、GPU 执行模型与存储层级底座

将 GPU 中的单个 **SM（Streaming Multiprocessor，流多处理器）** 视为一个独立计算车间，可以快速对齐逻辑线程模型与物理硬件资源：

- **Grid → Thread Block (CTA) → WarpGroup → Warp → Thread**：**Warp（32 线程）** 是 SM 内 SIMT 调度与发射的最小硬件单位；Hopper 起新增 **WarpGroup（4 Warp = 128 线程）** 作为 WGMMA 的协同执行粒度。
- **三套独立计算管线**：SM 内同时存在 **Tensor Core**（专算矩阵乘累加 MMA）、**CUDA Core**（通用 FP32 / INT32 标量与向量运算）与 **SFU / MUFU**（Special / Multi-Function Unit，专算 `exp2`、`rcp`、`rsqrt` 等超越函数）。三者硬件独立，是 FlashAttention-3 实现 GEMM 与 Softmax 错峰重叠的物理前提。

### 1. 片上与片外存储层级对比

| 存储层级 | 作用域与类比 | 典型容量 | 访问延迟量级 | 核心工程瓶颈与优化抓手 |
| :--- | :--- | :--- | :--- | :--- |
| **Register File（通用寄存器）** | 线程私有，SM 总池共享 | 256 KB / SM（65,536 个 32-bit 寄存器） | ~1 cycle | 单线程上限 255 个寄存器；超额触发 **Register Spill** 溢出至 Local Memory（经 L1/L2/DRAM），导致性能急剧退化 |
| **TMEM（Tensor Memory）** | **SM100 Blackwell 新增**张量专用内存 | 256 KB / SM（128 lanes × 512 cols × 32-bit） | 片上专用低延迟通道 | 专存 `tcgen05.mma` 累加器与块缩放因子，彻底释放通用寄存器；由 `tcgen05.alloc / dealloc` 显式管理生命周期 |
| **Shared Memory / L1 Cache** | CTA 内共享（SM90+ 支持 Cluster DSMEM） | 每 SM 最高：SM80 164 KB、SM89 100 KB、SM90/100 228 KB | ~20–30 cycles | 划为 **32 个 4-byte Bank**；同 Warp 多线程撞入同 Bank 不同地址触发 **Bank Conflict**，需靠 Padding 或 **Swizzle** 消除 |
| **L2 Cache** | 全卡所有 SM 共享 | A100 40 MB · H100 50 MB · **RTX 4090 72 MB** · B200 ~126 MB | ~150–200 cycles | RTX 4090 超大 72 MB L2 极易缓存中小权重，微基准测试前必须显式清 L2，防止测出虚假带宽加速 |
| **HBM / GDDR（Global Memory）** | 全卡全局显存 | 24 GB – 192 GB | ~400–800 cycles | LLM Decode 与朴素 Attention 的核心瓶颈；依赖 **Memory Coalescing** 与 **Tiling** 提升片上数据复用 |

### 2. 五项底层核心机制

1. **SIMT 与 Warp Divergence**：同一 Warp 的 32 个线程共享同一程序计数器锁步执行；分支条件不一致时硬件通过 Active Mask 串行依次执行各分支，有效吞吐下降。
2. **Occupancy 与 Latency Hiding**：SM 通过在多个驻留 Warp 间零开销切换，用活跃计算隐藏长延迟访存。Occupancy 受 **寄存器用量、Shared Memory 用量、每 SM 最大 Block/Thread 上限** 联合制约；并非 Occupancy 越高越快（大 Tile 虽然降低 Occupancy 但提升数据复用率），只要足以掩盖访存与指令延迟即可。
3. **Memory Coalescing（合并访存）**：同一 Warp 内相邻线程访问全局显存中连续且对齐的 32B/128B 缓存行时，硬件可合并为极少显存事务；跨步或随机访问会严重浪费有效显存带宽。
4. **Shared Memory Bank Conflict 与 Swizzle**：Shared Memory 按 4 字节步长循环映射至 32 个 Bank（`bank_id = (byte_addr / 4) % 32`）。按列读取二维分块时易触发多路冲突。相较于浪费容量的传统 Padding，现代高性能内核（CUTLASS / CuTe / TMA）普遍采用 **Swizzle（异或重排）**，例如 `swizzled_col = col ^ (row % 8)`，在不增加额外 SMEM 占用的前提下使行列双向访问均无冲突。
5. **Roofline 与算术强度**：算术强度定义为 $I = \frac{\text{FLOPs} }{\text{Bytes} }$。低于硬件拐点（峰值算力 / 显存带宽）时为 **Memory-Bound**（如单并发 Decode），核心抓手是压缩字节搬运量（量化、融合、词表裁剪）；高于拐点时为 **Compute-Bound**（如长上下文 Prefill 或大 Batch GEMM），核心抓手是打满 Tensor Core 异步流水线与启用低精度硬件算力。

---

## 二、四代 NVIDIA GPU 架构断代深度对比（SM80 → SM100）

在算子移植与性能建模中，最常见的两个误判分别是：**将 Ada（SM89，RTX 4090）误认为“降级版 Hopper（SM90）”**，以及 **将消费级 Blackwell（SM120，RTX 5090）与数据中心 Blackwell（SM100，B200）混为一谈**。

![NVIDIA GPU 架构、Tensor Core 指令与 FlashAttention 协同演进全景](/images/gpu-arch-gemm-flashattention/gpu-arch-evolution.svg)

### 1. 四代核心硬件与指令断代对照

| 架构 / 代表卡 | 核心新增硬件特性 | 矩阵乘指令（发射粒度与操作数路径） | 原生低精度 | 关键工程边界与易踩陷阱 |
| :--- | :--- | :--- | :--- | :--- |
| **SM80 Ampere**<br/>A100 (HBM2e 2.0 TB/s) | `cp.async`（DRAM→SMEM 绕过寄存器异步拷贝）；3rd-Gen Tensor Core；2:4 结构化稀疏 | **`mma.sync`**（1 Warp = 32 线程同步发射；A、B、C 均驻留通用寄存器） | TF32 / FP16 / BF16 / INT8 | **无原生 FP8**；无 TMA / WGMMA；FP16 稠密峰值 312 TFLOPS，FP32 CUDA Core 19.5 TFLOPS |
| **SM89 Ada Lovelace**<br/>**RTX 4090 / L40S** | **原生 FP8** + **72 MB 超大 L2 Cache**；GDDR6X (~1.0 TB/s) | 仍是 **`mma.sync`**（血统延续 Ampere，仅扩展 FP8 形态） | **原生 FP8**（E4M3 / E5M2）；**无原生 FP4** | **无 TMA、无 WGMMA、无 `elect.sync`、无 PDL、无 Cluster**；无法运行 FA-3；72 MB L2 易导致微基准热缓存假加速 |
| **SM90 / SM90a Hopper**<br/>H100 / H200 | **TMA** 硬件搬运引擎 + **Cluster / DSMEM** + `elect.sync` + **PDL** + `mbarrier` + **`setmaxnreg`** 动态寄存器重分配 | **`wgmma.mma_async`**（4 Warp = 128 线程异步发射；直接从 SMEM 读矩阵 B/A；累加器 C 仍在寄存器） | 原生 FP8（软件侧管理 block scaling） | 引入 **Warp Specialization**；编译必须使用架构特化 **`-arch=sm_90a`**（通用 `sm_90` 无法发射 WGMMA） |
| **SM100 / SM100a Blackwell**<br/>B200 / GB200 | **TMEM（256 KB/SM 专用累加器内存）** + **2-CTA 协作 MMA** + **CLC** 动态 Tile 窃取 + 原生块缩放硬件单元 | **`tcgen05.mma` / UMMA**（**单线程异步发射**；累加结果直接写入 TMEM，0 占用通用寄存器） | **原生块缩放 FP4（NVFP4 / MXFP4）** / FP6 / FP8 | **区分 SM100 与 SM120**：RTX 5090 为 **SM120**，支持原生 FP4 与 TMA，但**无 TMEM、无 `tcgen05.mma`、无 2-CTA**；且 `sm_90a` WGMMA 在 SM100 上不可执行 |

### 2. 低精度数值格式与块缩放（Block-Scaled）量化对照

| 格式 | 位宽划分 (S-E-M) | 数值特性 | 缩放因子（Scale）机制 | 典型用途与硬件支持 |
| :--- | :--- | :--- | :--- | :--- |
| **FP16** | `1 - 5 - 10` | 精度高但动态范围窄（最大 65,504），易上溢 | 无（训练常需 Loss Scaling） | 全代支持；对离群激活值较敏感 |
| **BF16** | `1 - 8 - 7` | 与 FP32 同指数范围（~3.4e38），尾数略粗 | 无 | SM80+ 主力训练与默认推理精度 |
| **FP8 E4M3** | `1 - 4 - 3` | 最大 448，精度较高 | Per-Tensor / Per-Token / 128×128 Block Scale | **SM89 / SM90 / SM100 原生**；前向权重、激活与 KV Cache 主力 |
| **FP8 E5M2** | `1 - 5 - 2` | 最大 57,344，与 FP16 同指数位 | Per-Tensor / Block Scale | 反向传播梯度（动态范围优先于精度） |
| **NVFP4** | `E2M1 (4-bit)` | 16 个非均匀刻度，靠细粒度两级缩放保精度 | **每 16 元素共享 1 个 FP8 (UE4M3) Scale** + FP32 Tensor Scale（均摊约 4.5 bit/参数） | **SM100 / SM120 原生硬件指令**；SM89/SM90 无原生 FP4 Tensor Core，需走 **W4A16 Marlin 片上反量化** |
| **MXFP4** | `E2M1 (4-bit)` | OCP Microscaling 开放标准 | **每 32 元素共享 1 个纯指数 UE8M0 Scale**（均摊约 4.25 bit/参数） | SM100 原生 `mxf4` 块缩放 MMA；Scale 带宽低于 NVFP4，但离群值容忍略弱 |

::: tip 编译与跨代兼容硬约束
Hopper 的 WGMMA 与 Blackwell 的 `tcgen05.mma` 均属于架构特化指令，编译目标必须显式指定 **`sm_90a`** / **`sm_100a`**（后缀 `a` 表示 architecture-specific，放弃向未来代际的二进制前向兼容）。若仅编译通用 `sm_90` 或 `sm_100`，编译器会拒绝或静默回退至旧指令；同时，`sm_90a` 编译的 WGMMA 内核在 SM100 上无法执行，跨代部署必须分别编译与分发。
:::

---

## 三、三代 Tensor Core 矩阵乘指令演进：MMA → WGMMA → `tcgen05.mma`

三代矩阵乘指令的演进遵循两条清晰主线：
1. **指令发射与搬运的人力开销持续坍缩**：从 32 线程各自算址同步执行，演进到 1 线程发 TMA + 128 线程异步 WGMMA，再到 Blackwell 彻底变为 **1 线程发 TMA + 1 线程发 `tcgen05.mma`**；
2. **操作数与累加器持续迁出稀缺的通用寄存器**：从 `A/B/C` 全挤在通用寄存器，演进到 `A/B` 直读 Shared Memory，最终由 **TMEM（256 KB / SM）** 接管全部累加器 `C`。

![三代 Tensor Core 矩阵乘片上存储与数据流演进](/images/gpu-arch-gemm-flashattention/gemm-dataflow-evolution.svg)

### 1. 三代矩阵乘指令机制对比

| 代际与架构 | 核心指令与发射粒度 | 数据搬运与防冲突 | 操作数与累加器位置 | 同步原语 | 核心突破与残留瓶颈 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **第 1 代**<br/>SM80 / SM89 | `mma.sync`（PTX） / `wmma`（C++）<br/>**1 Warp = 32 线程同步** | 32 线程算址发 `cp.async`；软件 Swizzle + `ldmatrix` | A、B、C **全部驻留通用寄存器** | `cp.async.wait_group` + `__syncthreads()`，MMA 同步阻塞 | 绕过寄存器异步进 SMEM；但寄存器压力极大易 Spill，难与标量运算重叠 |
| **第 2 代**<br/>SM90a Hopper | `wgmma.mma_async`<br/>**4 Warp = 128 线程异步** | `elect_one()` 选 **1 线程发 TMA**；硬件自动边界处理与 Swizzle | B（及 SS 模式下的 A）**直读 SMEM**；累加器 C 仍在寄存器 | `mbarrier` + `wgmma.fence / commit_group / wait_group` | Warp Specialization 彻底解耦搬运与计算；但大 Tile 下累加器 C 仍挤占 128 线程寄存器 |
| **第 3 代**<br/>SM100a Blackwell | `tcgen05.mma`（UMMA）<br/>**单线程（1-thread）异步** | 1 线程发 TMA（支持 2-CTA 跨 SM 共享权重） | A/B 读 SMEM（或 A 读 TMEM）；**累加器 C 驻留 256 KB TMEM** | `tcgen05.alloc` + `tcgen05.commit` + `tcgen05.ld / dealloc` | 累加器 0 占用通用寄存器 + 单线程异步 + 2-CTA；需严管 TMEM 作用域与 Epilogue 写回带宽 |

### 2. 第 1 代（SM80 / SM89）：`WMMA` 与 `cp.async + ldmatrix + mma.sync`

早期 C++ 接口 `nvcuda::wmma` 将分块布局封装为黑盒（仅提供 16×16×16 等少数固定形状），无法精细控制寄存器布局或做算子内寄存器级融合。因此 CUTLASS、CuTe 与 FlashAttention-2 在生产中普遍直接调用底层 PTX **`mma.sync`**，配合 **`ldmatrix`**（单条 Warp 指令从 SMEM 转置加载矩阵片至 32 个线程寄存器）与多级 `cp.async` 环形缓冲：

```python
# SM80/SM89 执行范式（Ampere / RTX 4090）：32 线程各自算址搬运 + ldmatrix + 同步 mma.sync
for s in range(NUM_STAGES - 1):
    cp_async_gmem_to_smem(smem_A[s], gmem_A[s])     # 32 线程各自计算地址并提交异步拷贝
    cp_async_gmem_to_smem(smem_B[s], gmem_B[s])
    cp_async_commit_group()

for k_tile in range(num_k_tiles):
    cp_async_wait_group(NUM_STAGES - 2)             # 等待当前 stage 搬运完成
    __syncthreads()

    reg_A = ldmatrix_x4(smem_A[stage_read])         # 配合 Swizzle 从 SMEM 搬进通用寄存器
    reg_B = ldmatrix_x2(smem_B[stage_read])
    mma_sync_m16n8k16(reg_C, reg_A, reg_B, reg_C)   # 32 线程同步冲压，A/B/C 全占通用寄存器

    if k_tile + NUM_STAGES - 1 < num_k_tiles:       # 预取后续 K-tile
        cp_async_gmem_to_smem(smem_A[stage_write], gmem_A[k_tile + NUM_STAGES - 1])
        cp_async_gmem_to_smem(smem_B[stage_write], gmem_B[k_tile + NUM_STAGES - 1])
        cp_async_commit_group()
```

作为对照，标准 CUDA C++ `wmma` 接口书写简洁，但在高性能融合算子中缺乏对寄存器映射与片上 Swizzle 的直接掌控：

```cpp
#include <mma.h>
using namespace nvcuda;

__global__ void wmma_gemm_16x16x16(const half* A, const half* B, float* C, int M, int N, int K) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a_frag, A + row * K + k, K);
        wmma::load_matrix_sync(b_frag, B + col * K + k, K);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);  // fragment 内部线程映射不透明
    }
    wmma::store_matrix_sync(C + row * N + col, c_frag, N, wmma::mem_row_major);
}
```

### 3. 第 2 代（SM90 Hopper）：Warp Specialization + TMA + `mbarrier` + WGMMA

Hopper 引入了**角色分工（Warp Specialization）**与五大协同硬件原语：
- **TMA + `elect.sync`**：只需选出 1 个线程提交 Tensor Map 描述符，硬件自动完成多维边界裁剪、零填充与 SMEM 自动 Swizzle；
- **`mbarrier` 事务屏障**：Producer 预声明 `expect_tx(bytes)`，TMA 写完自动扣减字节数并翻转 phase，Consumer 等待对应 phase 即可消费；
- **`setmaxnreg` 动态寄存器重分配**：Producer 仅需极少寄存器（如 40 个/线程），调用 `setmaxnreg.dec` 将配额让渡给 Consumer（`setmaxnreg.inc` 至 232 个/线程）容纳大累加器；
- **WGMMA（SS / RS 双模式）**：4 Warp（128 线程）异步发射大块矩阵乘，直接从 SMEM 读取操作数（RS 模式支持 A 来自寄存器，便于 FlashAttention 直接将寄存器中刚算完 Softmax 的 $P$ 喂给 $PV$ 乘法）；
- **异步同步三件套**：`wgmma.fence` → 发射多条 `wgmma.mma_async` → `wgmma.commit_group` → `wgmma.wait_group<N>`（允许后台保留未完成组，实现与 Softmax 的深度交叠）。

```python
# SM90 执行范式（Hopper H100/H200）：Warp Specialization + 动态寄存器重分配 + 异步流水线
if is_producer_warpgroup:
    setmaxnreg_dec(40)                              # Producer 释放多余寄存器给计算组
    if elect_one():                                 # SM90 elect.sync 选主（SM89 不可用）
        for k_tile in range(num_k_tiles):
            buf = k_tile % NUM_STAGES
            empty_mbar[buf].wait(phase)             # 等待 Consumer 释放该环形槽位
            full_mbar[buf].expect_tx(BYTES_A + BYTES_B)
            tma_load_async(smem_A[buf], gmem_A_tmap, k_tile, full_mbar[buf])
            tma_load_async(smem_B[buf], gmem_B_tmap, k_tile, full_mbar[buf])
else:                                               # Consumer WarpGroup（128 线程）
    setmaxnreg_inc(232)                             # 吸收让渡寄存器存放大 Tile 累加器 reg_C
    for k_tile in range(num_k_tiles):
        buf = k_tile % NUM_STAGES
        full_mbar[buf].wait(phase)

        wgmma_fence()
        wgmma_mma_async(reg_C, smem_A[buf], smem_B[buf])  # 直读 SMEM，异步不阻塞
        wgmma_commit_group()
        wgmma_wait_group(0)                         # wait_group(1) 可留一组在飞并与 Softmax 重叠

        empty_mbar[buf].arrive()
```

### 4. 第 3 代（SM100 Blackwell）：`tcgen05.mma`（UMMA）+ TMEM + 2-CTA

Blackwell 彻底打破了「累加器挤占通用寄存器」的结构性瓶颈：每 SM 新增 **256 KB TMEM** 专存累加器与块缩放因子，矩阵乘指令改为**单线程异步发射**，并引入 **2-CTA Cluster MMA**（`cta_group::2` 让相邻两 SM 共享一半权重）与 **CLC（Cluster Launch Control）** 动态 Tile 窃取调度。

```python
# SM100 执行范式（Blackwell B200/GB200）：1 线程发 TMA + 1 线程发 tcgen05.mma + TMEM 累加器
tmem_C = tcgen05_alloc(num_tmem_cols)               # 显式分配 TMEM 列空间

if is_tma_warp and elect_one():                     # 1 线程发 TMA（2-CTA 可跨 SM 共享权重）
    for k_tile in range(num_k_tiles):
        buf = k_tile % NUM_STAGES
        empty_mbar[buf].wait(phase)
        tma_load_async(smem_A[buf], gmem_A_tmap, k_tile, full_mbar[buf])
        tma_load_async(smem_B[buf], gmem_B_tmap, k_tile, full_mbar[buf])

elif is_mma_warp and elect_one():                   # 连矩阵乘都只需 1 个线程异步发射
    for k_tile in range(num_k_tiles):
        buf = k_tile % NUM_STAGES
        full_mbar[buf].wait(phase)
        # 后台直接从 SMEM 消费 A/B（及块缩放 scale），累加器写进 TMEM，0 占用通用寄存器
        tcgen05_mma_async(tmem_C, smem_A[buf], smem_B[buf], accumulate=(k_tile > 0))
        tcgen05_commit(empty_mbar[buf])             # MMA 消费完 SMEM 后由硬件通知 Producer
    tcgen05_commit(epilogue_mbar)

elif is_epilogue_warpgroup:
    epilogue_mbar.wait()
    reg_out = tcgen05_ld(tmem_C)                    # 全部 K 算完后一次性从 TMEM 读出
    smem_out = epilogue_cast_and_store(reg_out)
    tma_store_async(gmem_C_tmap, smem_out)          # 经 SMEM + TMA Store 写回 HBM
    tcgen05_dealloc(tmem_C)                         # 必须成对释放 TMEM 防止死锁
```

---

## 四、FlashAttention 1 → 2 → 3 → 4：算法推导、代码与硬件协同

### 1. HBM 带宽墙与 IO 复杂度定量分析

标准注意力依次计算 $S = QK^T / \sqrt{d} \in \mathbb{R}^{N \times N}$、$P = \text{Softmax}(S) \in \mathbb{R}^{N \times N}$ 与 $O = PV \in \mathbb{R}^{N \times d}$。朴素分步实现必须将 $N \times N$ 的中间矩阵反复写回并读出 HBM，导致：

- **标准 Attention HBM 访问量**：$\Theta(Nd + N^2)$。例如 $N = 8192, d = 128$ 时，单个 Head 仅 FP16 的 $S$ 矩阵就高达 $128\text{ MB}$，显存容量与带宽双重受限。
- **FlashAttention HBM 访问量**：$\Theta\!\left(\frac{N^2 d^2}{M}\right)$（$M$ 为片上 SRAM 容量）。当 $M \gg d^2$ 时，HBM 访问量较标准实现缩减数倍至一个数量级，且**数学上 100% 精确等价**。

其核心机制可凝练为三点：**分块（Tiling）+ 在线归一化（Online Softmax）+ 反向重计算（Recomputation）**，使 $N \times N$ 中间矩阵全程仅流经片上 SRAM 与寄存器，绝不物化到 HBM。

### 2. 数学推导：从 Naive Softmax 到 Online Softmax 与延迟归一化

1. **Safe Softmax（3-pass）**：朴素 Softmax 在 FP16 下只要 $x_k > 11$ 就会因 $e^{x_k} > 65504$ 上溢为 `inf / NaN`。Safe Softmax 先扫整行求最大值 $m = \max_j x_j$，再扫整行求分母 $l = \sum_j e^{x_j - m}$，第三遍除以 $l$，但跨整行的全局依赖阻止了算子融合。
2. **Online Softmax 递推关系**：设前 $j-1$ 个 KV 块处理完后，片上寄存器维护局部最大值 $m_{\text{old} }$、局部指数和 $l_{\text{old} }$ 及**未归一化分子累加输出** $\tilde{O}_{\text{old} }$。新块得分 $S_{ij} = Q_i K_j^T / \sqrt{d}$ 到达时：

$$m_{\text{new} } = \max\!\left(m_{\text{old} },\; \text{rowmax}(S_{ij})\right), \qquad \alpha = e^{m_{\text{old} } - m_{\text{new} } } \le 1$$

$$P_{ij} = e^{S_{ij} - m_{\text{new} } }, \qquad l_{\text{new} } = l_{\text{old} } \cdot \alpha + \text{rowsum}(P_{ij}), \qquad \tilde{O}_{\text{new} } = \tilde{O}_{\text{old} } \cdot \alpha + P_{ij} V_j$$

依据指数律 $e^{x - m_{\text{old} } } \cdot e^{m_{\text{old} } - m_{\text{new} } } = e^{x - m_{\text{new} } }$，乘上标量 $\alpha$ 即可将全部历史块对齐到新的基准 $m_{\text{new} }$。

3. **FA-2 延迟归一化（Deferred Rescaling）**：内循环中不再每步乘除 $l_i$，仅在遍历完所有 KV 块后统一做一次除法 $O_i = \tilde{O}_i / l_i$，并仅额外向 HBM 写入 $O(N)$ 级别的行级标量 **logsumexp** $L_i = m_i + \log(l_i)$，供反向传播直接按 $P_{ij} = e^{S_{ij} - L_i}$ 重算注意力权重。

### 3. 可运行参考实现：FlashAttention-2 分块前向（PyTorch）

下面给出包含 **外 Q 内 KV、Online Softmax、延迟归一化、Causal Mask 与 `logsumexp`** 的完整 PyTorch 参考实现，与 `F.scaled_dot_product_attention` 数值误差在 `1e-6` 量级内：

```python
import math
import torch
import torch.nn.functional as F

def flash_attention_v2_forward(
    Q: torch.Tensor,  # [B, H, N, D]
    K: torch.Tensor,  # [B, H, N, D]
    V: torch.Tensor,  # [B, H, N, D]
    Br: int = 64,     # Query 分块行尺寸
    Bc: int = 64,     # Key/Value 分块列尺寸
    causal: bool = True,
):
    B, H, N, D = Q.shape
    scale = 1.0 / math.sqrt(D)
    O = torch.zeros_like(Q, dtype=torch.float32)
    L = torch.empty((B, H, N), device=Q.device, dtype=torch.float32)  # 行级 logsumexp

    # 外循环按 Q 块划分（在真实 GPU Kernel 中直接映射为 Grid 并行维度）
    for i in range(0, N, Br):
        q_end = min(i + Br, N)
        Q_i = Q[:, :, i:q_end, :].float()                             # [B, H, br, D]
        br = q_end - i

        # 片上寄存器仅维护 3 个状态变量：未归一化输出 O_i、最大值 m_i、分母和 l_i
        O_i = torch.zeros((B, H, br, D), device=Q.device, dtype=torch.float32)
        m_i = torch.full((B, H, br, 1), float("-inf"), device=Q.device, dtype=torch.float32)
        l_i = torch.zeros((B, H, br, 1), device=Q.device, dtype=torch.float32)

        # Causal Mask 下，超出当前 Q 块末尾的 KV 块全为屏蔽区，直接跳过（省约 50% 计算）
        kv_limit = q_end if causal else N

        # 内循环流式扫描 KV 块，S_ij 与 P_ij 绝不落地 HBM
        for j in range(0, kv_limit, Bc):
            k_end = min(j + Bc, N)
            K_j = K[:, :, j:k_end, :].float()
            V_j = V[:, :, j:k_end, :].float()

            S_ij = torch.matmul(Q_i, K_j.transpose(-1, -2)) * scale   # [B, H, br, bc]

            if causal and k_end > i:                                  # 仅对角线块需逐元素 Mask
                q_idx = torch.arange(i, q_end, device=Q.device)[:, None]
                k_idx = torch.arange(j, k_end, device=Q.device)[None, :]
                S_ij = S_ij.masked_fill(k_idx > q_idx, float("-inf"))

            # ---- Online Softmax 核心 5 行 ----
            m_blk = S_ij.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(m_i, m_blk)
            alpha = torch.exp(m_i - m_new)
            P_ij = torch.exp(S_ij - m_new)

            l_i = l_i * alpha + P_ij.sum(dim=-1, keepdim=True)
            O_i = O_i * alpha + torch.matmul(P_ij, V_j)               # 延迟归一化：此处不除以 l_i
            m_i = m_new

        # 全部 KV 扫完后统一除以 l_i，并将 O_i 一次性写回 HBM
        O[:, :, i:q_end, :] = O_i / l_i
        L[:, :, i:q_end] = (m_i + torch.log(l_i)).squeeze(-1)

    return O.to(Q.dtype), L

if __name__ == "__main__":
    torch.manual_seed(0)
    Q, K, V = [torch.randn(2, 4, 256, 64) for _ in range(3)]
    out_fa2, lse = flash_attention_v2_forward(Q, K, V, Br=64, Bc=64, causal=True)
    out_ref = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
    print("max_abs_diff:", (out_fa2 - out_ref).abs().max().item())    # 典型 < 1e-6
```

### 4. GPU / Triton 视角 Kernel 骨架（含 `exp2` 硬件指令优化）

真实 GPU 内核将外循环 `i` 直接映射为 2D Grid 并行维度；同时将自然指数 $e^x$ 等价改写为 $2^{x \cdot \log_2 e}$，直接命中硬件 `MUFU.EX2`（`exp2`）指令并把 $\log_2 e$ 吸收进缩放系数中：

```python
@triton.jit
def flash_attn_v2_kernel(Q, K, V, O, stride_qz, stride_qh, stride_qm, ...,
                         N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr):
    pid_m = tl.program_id(0)                      # 外循环按 Q 块展开为 GPU Block 并行
    pid_bh = tl.program_id(1)                     # Batch * Head 维度并行
    qk_scale = (1.0 / math.sqrt(HEAD_DIM)) * 1.4426950408889634  # 吸收 log2(e)，直调 MUFU.EX2

    q = tl.load(Q_block_ptr)                      # [BLOCK_M, HEAD_DIM] 全程驻留片上
    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for start_n in range(0, (pid_m + 1) * BLOCK_M, BLOCK_N):
        k = tl.load(K_block_ptr)
        v = tl.load(V_block_ptr)
        qk = tl.dot(q, k) * qk_scale              # Tensor Core GEMM 1
        # 对角线块施加 causal mask：未来位置置 -inf
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.math.exp2(qk - m_ij[:, None])      # 硬件 exp2，减少指令数
        alpha = tl.math.exp2(m_i - m_ij)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)  # Tensor Core GEMM 2
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    acc = acc / l_i[:, None]                      # 延迟归一化 + 单次写回 HBM
    tl.store(O_block_ptr, acc.to(O.dtype.element_ty))
```

### 5. FlashAttention 1 → 2 → 3 → 4 与硬件架构逐代对齐

| 版本 | 目标硬件架构 | 解决的核心瓶颈 | 关键算法与硬件协同设计 |
| :--- | :--- | :--- | :--- |
| **FA-1**<br/>(2022) | Ampere (SM80) | 传统 Attention 读写 $O(N^2)$ 显存带宽打满 | 1. **Tiling + Online Softmax**：消除 $N \times N$ 中间矩阵落盘；<br/>2. **反向重计算（Recomputation）**：前向仅存行级标量，反向现场重算 $S/P$ 省显存且降 IO。<br/>*局限*：外 KV 内 Q 导致 $O$ 反复读写；Block 内 **Split-K** 切 Warp 需走 SMEM 归约；A100 利用率约 30%。 |
| **FA-2**<br/>(2023) | Ampere (SM80)<br/>**Ada (SM89 / 4090)** | FA-1 并行度不足、Warp 通信重、非 GEMM 标量计算占比高 | 1. **外 Q 内 KV + 序列维并行**：小 Batch 长序列也能切数百 Block 铺满 SM，且 $O_i$ 仅写 HBM 一次；<br/>2. **延迟归一化**：压缩慢速 CUDA Core 标量开销（A100 Tensor Core 与 CUDA Core 算力相差 16 倍）；<br/>3. **Split-Q 替代 Split-K**：各 Warp 独占不同 Q 行，**Warp 间零 SMEM 通信**；Causal 跳过上三角块。A100 利用率提升至 **50%–73%**。 |
| **FA-3**<br/>(2024) | **Hopper (SM90a / H100)** | FA-2 在 H100 上同步串行仅跑 ~35%，浪费 TMA / WGMMA / FP8 | 1. **Warp Specialization + TMA 异步流水线**：Producer 提前预取下一块 KV，Consumer 专注 WGMMA；<br/>2. **Ping-Pong 跨 WarpGroup 重叠**：两个 WarpGroup 错峰复用独立的 Tensor Core 与 SFU/CUDA Core 管线，隐藏 Softmax 延迟（BF16 达 **~75% 峰值 / 740 TFLOPS**）；Intra-WarpGroup 2-stage 流水线进一步重叠 $PV$ 与下一轮 $QK^T$；<br/>3. **FP8 + 块量化 + Hadamard 旋转（Incoherent Processing）**：用随机正交矩阵摊平通道离群值，H100 FP8 吞吐达 **~1.2 PFLOPS**。 |
| **FA-4**<br/>(2025+) | **Blackwell (SM100a / B200)** | Blackwell 矩阵算力倍增而 MUFU `exp2` 几乎未涨，Softmax 成为新瓶颈 | 1. 全面切换 **`tcgen05.mma` + TMEM**：累加器驻留 256 KB TMEM 释放通用寄存器，反向引入 **2-CTA 协作**；<br/>2. **软件多项式 FMA 分担 `exp2`**：用富裕的 FP32 FMA 算力软件模拟部分指数运算，缓解 MUFU 瓶颈；<br/>3. **Conditional Rescaling**：块最大值几乎不变时跳过整行乘 $\alpha$ 重缩放，并基于 **CuTe-DSL** 重构。 |

::: info Decode 阶段短板补全：FlashDecoding（Split-KV）
FA-2 的序列维并行依赖 Query 长度 $N_q$ 足够大（如 Prefill）。在纯 Decode（$N_q = 1$）且小 Batch、GQA 场景下，独立 Block 数极少（如 `BS=1, KV_heads=8` 仅 8 个 Block），大量 SM 闲置。**FlashDecoding（Split-KV）** 沿历史 KV 序列额外切分为多段并行计算局部 $(O^{(s)}, L^{(s)})$，最后用轻量 Reduce Kernel 按 `logsumexp` 精确归并，重新打满 Decode 显存带宽（当 KV 很短或大 Batch 已打满 SM 时则关闭 Split-KV 避免合并开销）。
:::

---

## 五、关键机制辨析与工程常见问题

### 1. 架构与底层硬件机制

1. **为什么 RTX 4090（SM89）支持原生 FP8 却无法运行 FlashAttention-3？**  
   SM89（Ada）延续 Ampere 微架构，仅补齐了原生 FP8 `mma.sync` 与 72 MB L2 Cache，缺失 Hopper（SM90）核心硬件原语——TMA、WGMMA、Cluster/DSMEM、`elect.sync`、`setmaxnreg` 与 PDL。FA-3 的异步流水线与 Ping-Pong 调度强依赖 TMA 与 WGMMA，因此在 4090 上最高运行 FA-2（或 FlashInfer / Triton 后端）。
2. **为什么生产级算子库（CUTLASS / CuTe / FlashAttention）舍弃 `nvcuda::wmma` 改用 PTX `mma.sync`？**  
   核心在于四点：① `mma.sync` 提供更细粒度的指令形状（如 `m16n8k16`）；② 线程-元素寄存器映射完全透明，允许在片上直接完成 `QK^T → Softmax → PV` 融合规约（`wmma::fragment` 为黑盒布局）；③ 可与 `ldmatrix` + Swizzle 精确配合消除 Bank Conflict；④ 寄存器占用更可控，避免编译器保守分配引发 Spill。
3. **Hopper 上 Warp Specialization 为什么必须搭配 `setmaxnreg`？**  
   Producer Warp 在 TMA 加持下仅需极少寄存器即可驱动异步搬运，若与 Consumer 均分寄存器配额会造成严重浪费；通过 `setmaxnreg.dec` / `setmaxnreg.inc` 动态重分配后，Consumer 可获得充裕寄存器容纳大 WGMMA 累加器而不发生 Spill。
4. **Blackwell 的 TMEM 解决了什么瓶颈？RTX 5090（SM120）是否具备同等能力？**  
   WGMMA 的累加器仍驻留通用寄存器，制约了更大 Tile 与多级流水线深度；SM100 新增 256 KB/SM 的 TMEM 专存累加器并支持单线程发射 `tcgen05.mma`，彻底释放通用寄存器。而消费级 RTX 5090 属于 **SM120**，支持原生块缩放 FP4 与 TMA，但**不含 TMEM、`tcgen05.mma` 与 2-CTA MMA**，不能直接执行面向 `sm_100a` 的内核。
5. **在 RTX 4090（72 MB L2）上做算子微基准测试为何容易出现虚假加速？**  
   中小 Linear 或 Skinny GEMM 权重往往小于 72 MB，循环测速时权重会常驻高速 L2 Cache 而非从 GDDR6X 冷读，导致测速失真。严谨基准测试必须在每次迭代前用大于 L2 容量的独立缓冲区显式执行 **L2 Cache Flush**，并最终以端到端（E2E）解码延迟 / 吞吐回归验收。

### 2. FlashAttention 算法与数值边界

6. **FlashAttention 反向传播增加了重计算 FLOPs，为何整体反向反而更快？**  
   标准 Attention 反向需从 HBM 读回庞大的 $N \times N$ 概率矩阵 $P$，严重受限于显存带宽；FlashAttention 仅需读取 $O(N)$ 的行级 `logsumexp` 并在高速片上重算 $S_{ij}, P_{ij}$，省下的 $O(N^2)$ HBM 访存时间远超重计算消耗的算力时间。
7. **为什么 FA-2 的 Split-Q 可以消除前向 Warp 间通信，但反向仍需要归约/原子加？**  
   前向按 Q 行切分后，不同 Warp 负责互不重叠的输出行 $O_i$，读共享的 KV 互不干扰；而反向按列块并行计算 $dK, dV$ 时，多个列块都需要向同一份 $dQ$ 累加梯度，因此必须通过原子操作或显式归约保证正确性。
8. **FA-3 中的 Hadamard 正交旋转为何既不改变 Attention 数学结果又能降低 FP8 误差？**  
   对 $Q, K$ 同时右乘同一随机正交矩阵 $H$（满足 $H H^T = I$）后，内积满足 $(QH)(KH)^T = Q H H^T K^T = Q K^T$，数学上严格等价；但正交变换将集中在少数通道的离群尖峰能量均匀分散到全部维度，显著压缩了块量化 Scale 的动态范围拉扯，从而把 FP8 注意力数值误差压到极低水平。
9. **FA-4 为何需要用普通 FP32 FMA 软件多项式分担 `exp2`？**  
   Blackwell 上 Tensor Core 算力相较 Hopper 再度翻倍，但 SM 内的硬件特殊函数单元（MUFU）吞吐几乎未同比例扩展，导致 `exp2` 成为新的限速瓶颈；借用相对空闲的通用 FP32 FMA 管线软件模拟部分指数计算，并结合 Conditional Rescaling 跳过无谓缩放，重新对齐了计算与 Softmax 流水线。

---

## 六、跨代迁移工程复盘：从 RTX 4090（SM89）到 H100 / B200

结合我在单张 RTX 4090（SM89）上推进 [Qwen4-35B-A3B-FP8 原生 MTP 单卡推理优化（vLLM PR #73269）](/projects/qwen4-mtp-vllm-sm89) 的实战经验，当同一套推理优化方案从 **SM89（RTX 4090）** 迁移至 **SM90（H100 / H200）** 或 **SM100（B200）** 时，核心工程决策会沿三条硬件边界发生切换：

1. **`draft lm_head` 量化路径（NVFP4 Marlin W4A16 → FP8 W8A8 / 原生 FP4）**  
   RTX 4090 没有原生 FP4 Tensor Core。在单并发（`BS=1`）极端 Memory-Bound 区间，复用 **W4A16 NVFP4（Marlin）** 靠 ~4.5-bit 极致压缩权重搬运量并在片上反量化回 BF16 计算，配合词表裁剪将 3 次 `draft lm_head` 耗时由 `3.19 ms` 降至 `0.50 ms`。但该路径在高并发 Compute-Bound 场景下受限于反量化与 BF16 算力上限——在 4090 高并发下应切换原生 **FP8 W8A8**；而在 **Blackwell（B200 SM100 / 5090 SM120）** 上，原生块缩放 FP4 Tensor Core 可同时覆盖单并发带宽受限与高并发算力受限两类负载。
2. **Skinny GEMM 内核跨代兼容（`CuteSkinnyGemm` / vLLM PR #73269）**  
   由于 SM89 缺失 Hopper 的 `elect.sync`（`cute.arch.elect_one()`）、PDL 与 TMA/WGMMA，SM89 适配必须将 `elect_one()` 回退为 `lane_idx() == 0`、关闭 PDL，且在扫配置基准时显式清理 **72 MB L2 Cache** 以规避 `static_k` 热缓存假加速；迁移至 SM90 / SM100 后，则可直接启用 TMA、PDL 乃至基于 `tcgen05.mma` + TMEM 的新一代窄矩阵乘流水线。
3. **Attention 后端随架构自动演进**  
   在 4090（SM89）上，Prefill 与投机验证运行 **FlashAttention-2**（Decode 配合 Split-KV / FlashInfer）；切至 **H100 / H200（SM90a）** 可无缝启用 **FlashAttention-3**（依托 TMA + WGMMA + Ping-Pong 与 FP8 Hadamard 旋转进一步压缩长上下文延迟）；在 **B200（SM100a）** 上则进一步演进至基于 `tcgen05.mma` + TMEM 的 **FlashAttention-4（CuTe-DSL）**。
