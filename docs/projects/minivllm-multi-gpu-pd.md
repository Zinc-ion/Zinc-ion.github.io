---
title: "Mini-vLLM 单机多卡推理服务与 P/D 分离优化（Qwen3-14B）"
badge: "AI Infra · 多卡 P/D 分离"
period: "2026.11"
date: 2026-11-23
metrics: "中段最长 ITL P95 354 → 51 ms（0/32 >500 ms） · 到第 2 token P50/P95 9.02/13.05 → 2.08/4.35 s · 吞吐 95.07 tok/s（达原生 vLLM 80.5%）"
summary: "基于开源 mini-vLLM 面向无 NVLink / 无 GPU P2P 单机多卡环境构建 Qwen3-14B（3×4090）1P2D 推理服务：完成 Chunked Prefill 对照基线、控制/数据面解耦与双槽 pinned 逐层 40 帧 TCP 重叠传输、动态 FP8 KV 量化及原生 vLLM 0.34.0 同机九组横向锚定。"
tags:
  - Mini-vLLM
  - P/D分离
  - 多卡推理
  - FP8 KV Cache
  - Chunked Prefill
  - Triton
featured: true
order: 3
---

# Mini-vLLM 单机多卡推理服务与 P/D 分离优化（Qwen3-14B）

> **项目定位**：基于开源 `mini-vLLM` 二次开发单机多卡推理服务原型，在**无 NVLink、无可用 GPU P2P（`CNS`）、不依赖高速 RDMA** 的单机多卡约束下，围绕 `Qwen3-14B`（4K 输入 / 1K 输出、全局并发 4）完成从共置基线、P/D 分离与逐层流水线交接、动态 FP8 KV 量化到原生 `vLLM 0.34.0` 同机横向锚定的完整闭环。开源仓库：[Zinc-ion/multi-gpu-llm-serving](https://github.com/Zinc-ion/multi-gpu-llm-serving)。

---

## 一、实验口径与真实硬件边界

### 1.1 任务设定

| 维度 | 配置与约束 |
| :--- | :--- |
| **目标模型** | `Qwen3-14B` BF16（权重 `29.54 GB`，40 层 / 40 Q heads / 8 KV heads，GQA 5:1，`head_dim = 128`，页长 `block_size = 256`） |
| **部署并行度** | 三卡全 `TP1`（单卡 48 GiB 可完整容纳权重；40 Q heads 与 8 KV heads 均无法整除 3）；前期另在 4×L40S 上完成 `TP2` 独立验证与数值修复 |
| **核心工作负载** | 固定 **4,096 输入 / 1,024 输出**、全局并发 **4**、8 条预热 + **32 条正式请求**；`temperature = 0`（greedy）、`ignore_eos = true`、关闭 Prefix Caching |
| **单卡 KV 池预算** | 主实验固定每卡 `80 blocks × 256 = 20,480 tokens`；单条 4K/1K 请求在 D 端预留 20 页，跨卡交接 prompt 对应的 **16 页** |

### 1.2 物理硬件拓扑实测

三卡主实验运行在双路 EPYC 9534 服务器上的 3 张 48 GiB RTX 4090（PCIe Gen4 x16）上，实测硬件约束如下：

- **`nvidia-smi topo -p2p r / w` 全为 `CNS`（Chipset Not Supported）**：无 NVLink 且无可用 GPU P2P，主机亦未加载 `nvidia_peermem` / `gdrdrv`；跨卡 KV 必须经主存中转。
- **拓扑隔离**：GPU 0/1/2 同属 NUMA 0（卡间为 `NODE`，即同 NUMA 跨 Host Bridge，非同 PCIe Switch），配合 `numactl --cpunodebind=0 --membind=0` 控制跨 Socket 主存干扰。
- **主存两跳微基准**（2,560 MiB payload）：单卡 DMA H2D `26.83 GB/s`、D2H `26.35 GB/s`，`GPU0 → pinned 主存 → GPU1` 串行两跳中位带宽 **`13.295 GB/s`**（按同带宽外推 640 MiB 约 `50.5 ms`）。而最初整包交接耗时达 **`6.346 s`**（`~100.9 MiB/s`），相差两个数量级，直接指明软件搬运、网关转发与排队阻塞才是主矛盾。

---

## 二、五阶段问题驱动演进

### 阶段 1：Chunked Prefill（B1 对照基线）量化共置残余停顿

三卡 `Whole` 共置（`97.33 tok/s`）下，新到达的 4K 整段 Prefill 会阻塞在途 Decode，导致 **16/32 条请求**在中段遭遇 `>500 ms` 卡顿（每请求最长中段 ITL `max_mid` P95 高达 **`860.4 ms`**）。

借鉴 **Sarathi-Serve（OSDI 2024）** 的 Decode-first 混批思路，我在引擎中从零补齐了三块能力作为 **B1 对照基线**：

1. **`Scheduler` 显式 Decode-first 预算切片**（`src/myvllm/engine/scheduler.py`）：优先保证在途 Decode 每步各占 1 token，剩余预算（`max_num_batched_tokens = 1024`）再分配给未完 Prefill；
2. **支持 `cu_seqlens_q != cu_seqlens_k` 的 Triton Paged Prefill 内核**（`src/myvllm/layers/attention.py`）：按 `block_tables` 读取历史页，并用绝对位置 `k_len - q_len + offs_m` 构造因果掩码，使同批 Decode 行作为 `Q=1` suffix 统一前向；
3. **仅末 chunk 采样的 `logit_indices` 过滤**（`src/myvllm/engine/input_batch.py`、`model_runner.py`）：中间分块只推进 `num_cached_tokens` 写 KV、不触发 LM Head 与流式输出。

实测显示，Chunked 共置（`96.78 tok/s`）虽将 `>500 ms` 请求压至 `2/32`，但把单次 ~850 ms 大卡顿切成了 **69 次 100–500 ms 停顿**，每请求最长中段 ITL P95 仍达 **`353.9 ms`**，证实仅靠分块共置无法彻底隔离 Prefill 对 Decode 的抖动干扰。

### 阶段 2：P/D 分离架构、1P2D 配比选型与双层有界 FIFO

切入 P/D 分离后，从零搭建了独立 `PDWorker`（`_Owner` 单线程状态机）、`PrefillCore` / `DecodeCore` 与 `PDGateway`（容量感知路由 + 异步 `booking` 预记账防超卖 + 双层有界 FIFO）：

- **为什么选 1P2D 而非 2P1D**：4K/1K 下单请求首 token 前耗时约 1–2 s，但随后 1,023 步自回归 Decode 驻留约 40 s；1P2D 将 D 端总 KV 页预算由 80 扩至 160 页并分摊并发写压。在 BF16 整包配比对照轮（`77.54 vs 74.23 tok/s`，路由排队 `0/32 vs 9/32`）以及 4K/1K 与 1K/4K 共 **12 次固定时间线 FIFO 配对回放（192/192 成功）** 中，1P2D 在 **12/12** 次配对中均获得更低 TPOT P50 与更高吞吐（仅在极长输入极短输出或极端 TTFT 目标下需另评估 2P1D）。
- **双层有界 FIFO**：网关提供入口准入 FIFO（`admission_queue_size`）与路由容量等待 FIFO（`route_queue_size`）。在 4K/1K 2P1D 整包轮中，路由 FIFO 接住了 `9/32` 条容量不足请求（等待 P50 `0.93 s`，0 次 503）；12 次固定时间线配对回放中入口 FIFO 分别接住 `12/48`（1P2D）与 `16/48`（2P1D）次入队，合计 `192/192` 全部成功。*（注：最终 `dev` 正式复测因客户端并发上限与活跃位同为 4，实际入队 0 次，仅验证集成路径可稳定完成。）*

### 阶段 3：控制/数据面解耦与双槽 pinned 逐层 40 帧直连 TCP

初始整包 P/D 将 640 MiB KV 经由单线程 Python 网关两跳转发（`P → Gateway → D`），且 P 端同步分页 D2H + `.tobytes()`、D 端同步 `bytearray` + H2D 阻塞解码线程：

- 端到端有效交付效率仅 `640 MiB / 6.346 s ≈ 100.9 MiB/s`（诊断拆解 P50：P `export 1.22 s` + `P→GW pull 2.28 s` + `GW→D push 1.05 s` + D `restore 0.84 s`）；
- 客户端首二间隔 `itl[0]` P50/P95 飙升至 **`7.622 / 11.002 s`**，D 端同步 `restore` 还造成 **`18/32`** 条请求中段卡顿 `>500 ms`，吞吐跌至 `78.54 tok/s`。

**架构重构（物理仍走主存 + Loopback TCP，改变拓扑、内存与传输时机）**：

```text
控制面（KB 级 JSON）：Gateway ◄──► P (_Owner) / D (_Owner)
数据面（40 帧直连）：
P 显存 ─(独立 copy stream 异步 D2H)─→ P 双槽 pinned Host Buffer (2×16 MiB)
      ─(发送线程 memoryview 直连 raw TCP)─→ D 接收 ─→ D 双槽 pinned Host Buffer (2×16 MiB)
      ─(独立 copy stream 异步 H2D + 逐帧 ACK + 末帧 copies_done 屏障)─→ D 显存
```

1. **Phase 1（建连与预留）**：网关协调 `open_d → prepare_p → describe_early → reserve_early`（D 原子锁 20 页并提前分配前 16 页物理 `block_table`）→ P `connect_pipeline` 直连 D 数据端口后入调度；
2. **Phase 2（40 层流水重叠）**：P 前向为 40 层注册 `forward_hook`，每层写完 KV 记 `compute_ready` Event，由独立 copy stream 合并连续物理页异步 D2H 写入 2 槽 pinned buffer（满槽 `Condition.wait` 背压），发送线程用 `memoryview` 零拷贝直发，D 端独立 copy stream 异步 H2D 并在第 39 层 `finish()` 等全槽落盘且在计算流 `wait_event` 后返回 `copies_done=true`；
3. **Phase 3（安全收口与分态回收）**：P 前向 `finally` 块强制 `drain_copies()`，确保源块释放前异步 D2H 全部完成；断线/取消时 P 先 `drain_copies` 再 `thread.join`，D 先 `finish()` 排空 H2D 再按会话状态分流释放物理块。

**关键实测证据**：
- **不改精度（纯 BF16 640 MiB）切换至逐层直连**，`itl[0]` P50 即由 `7.622 → 0.212 s`，中段停顿 `18/32 → 0/32`，吞吐回升至 `91.54 tok/s`；
- **传输后端选型（淘汰 Mooncake 0.3.14 主存 TCP）**：同轮 BF16 逐层 1P2D 对照中，强制走纯主存 TCP 的 `mooncake-transfer-engine 0.3.14` 吞吐为 `83.59 tok/s`（较原生双缓冲 socket `93.15 tok/s` 低 **10.3%**，且出现 `14/32` 中段长停顿），因此在无 RDMA 单机主存场景下保留原生双缓冲 socket。

### 阶段 4：动态 per-token-head FP8 KV 量化与 BF16 query 点积修复

实现运行时动态 `per-token-head` E4M3FN KV 量化（SM89 上先奇舍入至 FP16 再转 E4M3FN 防止两次舍入误差）与 Triton kernel 内按页反量化读回，将单请求 4K KV 交接量由 **640 MiB** 压缩至 **330 MiB**（`320 MiB data + 10 MiB FP32 scale`，减少 **48.44%**；固定 20K 池由 `3.125 GiB` 降至 `1.611 GiB`），P/D wire 协议直接透传原始 `data + scale`，不重新量化。

- **修复 FP32 点积性能回退**：默认 `fp8_prefill_compute_dtype = "float32"` 曾导致 FP8 整包 1P2D 的 TTFT P50 飙升至 `34.836 s`、吞吐跌至 `41.32 tok/s`（甚至引发 2P1D 反超 1P2D）。借鉴 vLLM 切至 `query` 模式（FP32 反量化后 cast 回 `q.dtype` BF16 参与点积，softmax 与累加器仍留 FP32），恢复至 TTFT P50 `0.896 s`、吞吐 `88.27 tok/s`（这是修复点积精度回退，而非宣称算子加速）。
- **公平口径核算（正视耗时前移）**：逐层重叠将部分等待前移至首 token 前，使最终版 TTFT P50 由整包的 `1.027 s` 升至 `1.864 s`；因此跨模式公平衡量端到端响应需采用逐请求 **到第 2 token（`TTFT + itl[0]`）**：相比 BF16 整包，P50/P95 从 **`9.017 / 13.049 s`** 压降至 **`2.082 / 4.347 s`（-76.9% / -66.7%）**；相比 BF16 逐层，FP8 将 TTFT P95 由 `3.858` 进一步降至 **`2.627 s`**，吞吐提至 **`95.07 tok/s`**。

---

## 三、九组完整横向对照（含同机原生 vLLM 0.34.0 锚定）

在相同 3×RTX 4090、相同 4K/1K 32 条正式清单、关闭 Prefix Caching 与相同压测客户端下，将自研 5 组方案与上游原生 **vLLM 0.34.0**（`FlashInfer 0.7.3`、`NIXL 1.5.2`）4 组配置同尺对比（32/32 成功，延迟均以 **P50 / P95** 成对报告）：

| 引擎与配置 | 关键特性 | 输出吞吐 (tok/s) | TTFT P50/P95 (s) | 首二间隔 P50/P95 (s) | 到第 2 token P50/P95 (s) | TPOT P50/P95 (ms) | 最长中段 ITL P50/P95 (ms) | 中段 >500ms | E2E P50/P95 (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **mini-vLLM Whole 共置** | 3×TP1, eager, BF16 | 97.33 | 0.841 / 0.881 | 0.040 / 0.112 | 0.884 / 1.344 | 39.45 / 40.56 | 445.6 / 860.4 | 16/32 | 41.33 / 42.36 |
| **mini-vLLM Chunked 共置** | 3×TP1, eager, 分块 1024 | 96.78 | 0.911 / 1.376 | 0.039 / 0.041 | 0.956 / 1.416 | 39.26 / 40.53 | 221.3 / 353.9 | 2/32 | 41.44 / 42.53 |
| **mini-vLLM BF16 整包** | 1P2D, eager, 网关两跳 | 78.54 | 1.027 / 3.035 | 7.622 / 11.002 | 9.017 / 13.049 | 49.16 / 50.89 | 505.9 / 963.8 | 18/32 | 52.14 / 56.17 |
| **mini-vLLM BF16 逐层** | 1P2D, eager, 40 帧 TCP | 91.54 | 2.004 / 3.858 | 0.212 / 1.972 | 2.237 / 4.701 | 40.19 / 42.03 | 53.6 / 62.2 | 0/32 | 43.43 / 46.47 |
| **mini-vLLM 最终版 (dev)** | **1P2D, FP8 动态 + 逐层 + FIFO** | **95.07** | **1.864 / 2.627** | **0.202 / 1.830** | **2.082 / 4.347** | **39.65 / 41.12** | **46.9 / 51.2** | **0/32** | **42.36 / 44.43** |
| **原生 vLLM V1（默认共置）** | 3×TP1, CUDA Graph + FA2, 2048 | 118.08 | 0.913 / 0.936 | 0.028 / 0.031 | 0.945 / 1.067 | 32.21 / 33.10 | 412.3 / 421.3 | 1/32 | 33.88 / 34.79 |
| **原生 vLLM V1-aligned** | 3×TP1, eager, FA2, 1024 | 115.64 | 0.917 / 0.953 | 0.029 / 0.031 | 0.949 / 0.995 | 32.75 / 33.80 | 209.0 / 220.3 | 0/32 | 34.44 / 35.51 |
| **原生 vLLM V2a（BF16 1P2D）** | 1P2D, CUDA Graph + FA2 + NIXL | 116.63 | 1.637 / 2.896 | 0.028 / 0.030 | 1.666 / 2.924 | 32.42 / 32.44 | 36.2 / 36.6 | 0/32 | 34.79 / 36.07 |
| **原生 vLLM V2b（FP8 1P2D）** | 1P2D, CUDA Graph + FlashInfer + NIXL | **120.64** | **1.362 / 2.536** | **0.028 / 0.029** | **1.391 / 2.564** | **31.56 / 31.58** | **35.7 / 36.4** | **0/32** | **33.66 / 34.82** |

**核心横向洞察**：
1. **吞吐锚定**：纯 Python/Triton 白盒原型（`95.07 tok/s`）达到原生 vLLM 默认共置的 **80.5%**、eager 对齐共置的 **82.2%**、原生 FP8 1P2D 的 **78.8%**；
2. **跨引擎复现 P/D 隔离价值**：原生 vLLM 默认共置（2048 预算）的最长中段 ITL P95 仍高达 **`421.3 ms`**（20/32 条 `>300 ms`），收紧到 1024 预算仍为 `220.3 ms`；切到 1P2D 后降至 `36.4–36.6 ms`。自研最终版 **`51.2 ms`** 较自研 Chunked 共置降 **6.9×**、较原生默认共置降 **8.2×**；
3. **UCX 底层通道探针**：原生 `V2a` 独立复跑探针抓到 NIXL GET 实际走本机 10 Gb/s 网卡 `rc_mlx5/mlx5_0:1` 的 `software emulation` 环回（`640 MiB / 655.7 ms ≈ 1.02 GB/s`），而自研方案零 RDMA/RoCE 依赖，仅用主存 Loopback TCP 逐层重叠即做到第 2 token P50 `2.08 s`（vs 原生 `1.67 s / 1.39 s`）。

---

## 四、两次深度排障与负结果消融

### 1. P 端 `_Owner` 单队列控制 RPC 队头阻塞（定位 `itl[0]` P95 = 1.83 s）

最终版逐层 `itl[0]` P50 仅 `202 ms`（`wait_pipeline` 残余 `78 ms`），但 P95 跳至 `1.83 s`。我在独立插桩轮中对 `describe`、`commit_early`、`acknowledge_early`、`activate` 打 `monotonic_ns` 时间戳并与 P 端 `engine.step()` 对齐，定位出根因：

- `describe` 与 `acknowledge_early` 自身计算仅 **`0.18–1.95 ms`**，但在 4 并发撞车时必须在 P 端单线程 `_Owner` 命令队列中排队 **`0.78–1.65 s`**，等待新请求的整段 4K Prefill step 跑完——全部 6 次 `>500 ms` 排队与 4K Prefill step 的时间重叠率高达 **`99.54%–99.97%`**。
- **否决 P 端 1024 分块消融**：在实验分支开启 P 端 1024 分块以允许 RPC 插队后，`itl[0]` P95 确实从 `1.71` 骤降至 `0.27 s`（证实假说），但分块推迟了新请求首 token，使全局到第 2 token P95 反而从 **`3.93` 恶化至 `4.61 s`**、吞吐由 `94.82` 降至 `93.80 tok/s`，因此**果断否决未合入主线**，明确后续正确解法为控制面旁路（`describe` 读只读快照 + `ack` 投递延迟页回收队列）。

### 2. 前期 L40S 上 TP2 BF16 `o_proj` 提前舍入数值修复

前期在 4×L40S 上验收 `TP2` 时，tiny 模型 greedy 解码第 3 个 token 出现分歧（TP1 = `41`，TP2 = `62`）。逐层二分锁定第 0 层 `RowParallelLinear`（`o_proj`），离线重放精确复现首处 `113/320` 个元素数值差：旧实现每张卡先将局部 GEMM 舍入回 BF16（7 位尾数）再做 NCCL `all_reduce(SUM)` 产生二次舍入。修改为 CUDA BF16 `TP>1` 下保留 FP32 部分积并经 FP32 归约后再统一转回 BF16，修复后 tiny GPU 回归全过、Qwen3-14B 六组各 16 token 输出与 TP1 完全一致（代价值得诚实注明：Row all-reduce payload 由 2 B 增至 4 B/元素）。

---

## 五、正确性验证边界与相关深读

- **单并发 C1 严格对齐**：正式清单前 2 条 4K prompt × 2 条真实 P→D 路径共 4 组 greedy 输出，各有 **`1,024 / 1,024`** token ID 与同格式共置参考完全一致；历史双卡 BF16 亦覆盖 `255 / 256 / 257` token 跨页边界并通过有效 KV 逐字节核对。
- **高并发 C4 参照与局限**：C4 下 `dev` FP8 逐层与历史 FP8 逐层/整包全文重合 `24/32` 与 `22/32`（同批纯净原生 vLLM 0.34.0 BF16 组内部在 C4 下亦仅重合 `19–20/32`）；尚未运行 Math500 / MMLU 等任务级下游质量评测，属于后续待补项。

::: info 相关延伸阅读
- [Mini-vLLM 源码与核心组件笔记：Linear、FlashAttention/Triton、PagedAttention 与 KV Cache](/notes/inference/mini-vllm-implementation)
- [无 NVLink / P2P PCIe 下的四卡 vLLM 原生 P/D 分离实测与优化（Qwen3.8-27B）](/projects/vllm-4gpu-pd-optimization)
:::
