---
title: 代表项目总览
---

# 代表项目

这里集中整理我的代表性工程与科研项目，以 **AI Infra / 大模型推理优化** 为主线，同时涵盖 **AI4Science 物理海洋时空预测研究** 与 **LLM 训练/垂直领域实践**。

## AI Infra · 大模型推理优化（核心主线）

| 项目 | 硬件 / 框架 | 核心成果 |
| :--- | :--- | :--- |
| [Qwen4-35B-A3B-FP8 原生 MTP 投机解码单卡推理优化](/projects/qwen4-mtp-vllm-sm89) | RTX 4090 48G (SM89) · vLLM · CuTe-DSL · Marlin NVFP4 | 长对话 `K=6` 吞吐 `284.3 tok/s`（**+39.6%**），`draft lm_head` `3.19 → 0.50 ms`，**vLLM PR #73269 已合并**，GSM8K 全量持平 |
| [FlagOS 开放计算全球大赛｜MiniCPM5-2B 单卡推理优化](/projects/flagos-minicpm5-2b) | 天数 BI-V150 32G · vLLM · FlagOS · Triton | 4K / 16K 总吞吐 **+94% / +212%**，平均 TTFT **-60% / -71%**，P99 ITL **-59% / -81%**，Math500 Level 3 `96.2%` 达标（附 [1.4 万字完整工程复盘](/notes/profiling/flagos-minicpm5-deep-dive)） |
| [Mini-vLLM 单机多卡推理服务与 P/D 分离优化（Qwen3-14B）](/projects/minivllm-multi-gpu-pd) | 3×RTX 4090 48G · Mini-vLLM · Triton · TCP / FP8 KV | 控制/数据面解耦 + 双槽 pinned 逐层 40 帧 + 动态 FP8 KV（640→330 MiB）：最长中段 ITL P95 **`354 → 51 ms`**（0/32 >500ms），到第 2 token `9.02/13.05 → 2.08/4.35 s`，达同机原生 vLLM 吞吐 **80.5%**（[开源仓库](https://github.com/Zinc-ion/multi-gpu-llm-serving)） |
| [无 NVLink / P2P 下的四卡 vLLM 原生 P/D 分离定位与 KV 优化（Qwen3.8-27B）](/projects/vllm-4gpu-pd-optimization) | 4×RTX 4090 48G（双 NUMA）· vLLM v0.34.0 · NIXL / UCX | 192 请求共置 vs 原生 P/D 系统对照，拆解 C4 并发 TTFT 增量（71% P 侧 / 26% 交接，D 唤醒 `0.19–1.26 ms`），FP8 KV 少传 `110 MiB`（TTFT `-368 ms`），并定位 UCX `8 KB` 同步等待 `30.8 ms` 根因（附 [专项排查实录](/notes/profiling/vllm-pd-8kb-30ms-postmortem)） |

## AI4Science · 海洋时空预测研究

| 项目 | 方向 / 发表状态 | 核心成果 |
| :--- | :--- | :--- |
| [RECAF：两阶段气候态条件化框架](/projects/recaf-ai4science) | 物理海洋时空预测 · **ICASSP (CCF-B) 第一作者在投** | 提出 FSD 频域调制 + SRRA 残差修正，跨 U-Net/FNO/SimVP/Swin/TIDE-Net 五类骨干，三步预测 $p\text{CO}_2$ RMSE 较纯异常/原始场平均降 **3.08% / 7.86%** |

## LLM 训练底座与垂直领域实践

| 项目 | 技术栈 | 核心内容 |
| :--- | :--- | :--- |
| [从 0 到 1 的大语言模型实现与优化（25M）](/projects/llm-from-scratch-25m) | PyTorch · LLaMA3 · BBPE · AMP | 从零手写架构、6400 词表分词器、预训练、定制指令掩码 SFT 与 DeepSeek-R1 黑盒蒸馏 |
| [医学领域 LLM 实践：Qwen-7B CoT 微调与 LightRAG 问答](/projects/medical-llm-rag) | LLaMA-Factory · QLoRA · LightRAG · BGE-Reranker | 25K CoT 数据 4-bit 微调（+13% 指令遵循）；LightRAG + 知识图谱双通道检索与重排微调 |
