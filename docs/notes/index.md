---
title: 学习笔记总览
---

# 学习笔记

这里的笔记均精选自我的飞书云文档与知识库，覆盖 **AI Infra 大模型推理优化**、**InferRSI 体系化参考手册**、**AI4Science 物理海洋研究** 与 **Linux / GPU 集群实战运维**。

点击左侧目录树即可跨专题跳转，右侧「本页目录」支持章节定位，按 `Ctrl + K`（macOS 为 `⌘ + K`）可全站实时检索关键词。

## 六大专题导航

- **推理系统与架构**（`docs/notes/inference/`）：vLLM 参数/指标/Roofline、Continuous Batching、PagedAttention vs RadixAttention、投机解码、量化与并行、Mini-vLLM 手写拆解
- **性能调优与排障实战**（`docs/notes/profiling/`）：天数 BI-V150 Triton 内核优化全记录、四卡 vLLM 原生 P/D 8KB 拷贝 30ms 排障实录、Trace 健康态与异常形态速查
- **InferRSI 推理优化手册**（`docs/notes/inferrsi/`）：完整 00–04 五册连读——全景总览与架构图、通用优化方法论、CUDA 底层与核心算子、Host/OS/IO 与权重加载、主流引擎（vLLM V1 / SGLang / LMCache / DeepInfer）机制
- **AI4Science · 海洋建模**（`docs/notes/ai4science/`）：世界模型与物理海洋预测文献综述、全球近岸海域酸化 4D 重构排障与 v2 集成建模
- **Linux 与 GPU 集群运维**（`docs/notes/linux-ops/`）：GPU 丢卡定位、挖矿木马应急研判与止血、VS Code Remote CPU 打满排查、反向 SSH 隧道、多用户 SSH 公钥管理、tmux / 系统盘扩容 / CUDA 环境排错
- **工程实践与 AI 协作**（`docs/notes/workflow/`）：大型代码仓图谱化与多 Agent 编排实践、飞书精选发布工作流
