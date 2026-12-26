---
title: FlagOS 开放计算全球大赛｜MiniCPM5-2B 单卡推理优化
badge: AI Infra · Triton / FlagOS
period: 2026.10 - 2026.11
date: 2026-11-30
metrics: 4K/16K 总吞吐 +94% / +212% · 平均 TTFT -60% / -71% · P99 ITL -59% / -81%
summary: 基于 vLLM 与 FlagOS，在单张天数 BI-V150（32 GiB）上针对 MiniCPM5-2B（BF16，GQA 16Q/2KV）进行 Triton Attention 内核重写与混合批分流优化。
tags:
  - FlagOS
  - vLLM
  - Triton
  - Split-KV
  - CUDA Graph
  - GQA
featured: true
order: 2
---

# FlagOS 开放计算全球大赛｜MiniCPM5-2B 单卡推理优化

> **核心定位**：基于 **vLLM** 与 **FlagOS**，在单张国产算力卡 **天数 BI-V150（32 GiB）** 上优化 **MiniCPM5-2B（BF16，GQA 16Q/2KV）** 的 `4K / 16K` 推理（`1K` 输出、`64` 并发），全程严格沿用赛事启动参数与 **CUDA Graph（`FULL_DECODE_ONLY`）** 模式。

## 一、赛事官方规则端到端结果对比

| 评测指标 | 4K 输入（较实测基线） | 16K 输入（较实测基线） |
| :--- | :---: | :---: |
| **总吞吐量** | `2,000 → 3,878 tok/s`（**+94%**） | `969 → 3,020 tok/s`（**+212%**） |
| **平均 TTFT** | **-60%** | **-71%** |
| **P99 TTFT** | **-61%** | **-69%** |
| **P99 ITL** | **-59%** | **-81%** |
| **Math500 Level 3 准确率** | `96.2%`（`101/105`，与基线持平，达标线 `95%`） | — |

---

## 二、三阶段底层优化拆解

### 1. Prefill 分块与流水调优（42 层 Attention 耗时 -56%）

- **问题诊断**：默认 Triton 分块尺寸过小，在 `8:1` 的 GQA（`16Q / 2KV`）结构下块内 KV 复用率极低，访存与调度开销大；
- **分块调优**：贴合 `8:1` GQA 结构调大分块，单 block 覆盖 Query token 由 **`2 → 16`**、KV tile 由 **`32 → 64`**，16K Chunked Prefill 单层耗时由 **`65.6 ms` 降至 `20.1 ms`**；
- **流水级数调优**：在固定分块下将软件流水 `num_stages` 由 **`3 → 1`**，减轻片上资源压力，单层耗时进一步降至 **`8.9 ms`**；
- **整网实测**：42 层 Prefill Attention 总耗时由 **`855 ms` 降至 `376 ms`**（**-56%**）。

### 2. 兼容 CUDA Graph 的动态 Split-KV（单层 Decode -49.1% / -47.3%）

- **问题诊断**：固定 KV 分段数在不同上下文长度下存在显著固定开销或并行度不足，同时 `FULL_DECODE_ONLY` CUDA Graph 模式要求静态 Launch 参数，不能依赖主机侧动态改 Grid；
- **GPU 侧动态分段**：使用 **Triton** 实现完全在 GPU 侧完成的动态 **`4 / 8 / 16` 分段** 与 **FP32 精确归并**，兼容 CUDA Graph 静态回放；
- **微架构参数调优**：针对 BI-V150 硬件特性调优 `head_tile`（`16 → 8`）、`warp`（`4 → 2`）与流水级数（`3 → 1`）；
- **收益**：在 4K / 16K CUDA Graph 回放下，单层 Decode Attention 延迟较 vLLM 原生分别降低 **`49.1%` / `47.3%`**。

### 3. 混合批（Chunked Prefill + Decode）Attention 分流（单步 -49%）

- **问题诊断**：在 Chunked Prefill 与 Decode 组成的混合批（Mixed Batch）中，原生实现会整体回退至无 Split-KV 内核，导致长上下文 Decode 请求严重退化；
- **无侵入后端分流**：**不修改上层调度器**，直接在 Attention 后端将批首连续的 Decode 请求（`q_len = 1`）分流至优化后的 Split-KV 内核执行；
- **收益**：固定混合批场景下单步耗时由 **`495 ms` 降至 `253 ms`**（**-49%**）。

::: info 正确性与精度守恒
所有 Triton 内核与分流改造均通过赛事精度回归校验：**Math500 Level 3** 评测准确率 **`96.2%`（101 / 105）**，与官方实测基线持平（达标线 95%）。
:::

## 三、延伸阅读：完整工程排障与内核调优全记录

从首次 Profiling 定位热点、修改 Triton Prefill 分块与动态 Split-KV，到混合批分流和整版验收的完整代码与实验轨迹，详见延伸复盘：

👉 [天数 BI-V150 推理优化全记录：从首次 Profiling 到 Triton 内核验收](/notes/profiling/flagos-minicpm5-deep-dive)
