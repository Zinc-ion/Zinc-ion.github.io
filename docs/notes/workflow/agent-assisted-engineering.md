---
title: "Agent 协作工程实践：大型代码仓图谱化、多 Agent 编排与优化纪律"
date: 2026-12-09
summary: "总结在 vLLM 等大型 AI Infra 仓库中使用 CodeGraph 代码图谱化、多 Agent 编排与分级证据验证约束单因素迭代的实战经验。"
tags:
  - "Agent协作"
  - "Harness Engineering"
  - "工作流"
  - "vLLM"
featured: false
order: 1
---
# Agent 协作工程实践：大型代码仓图谱化、多 Agent 编排与优化纪律

在面向 vLLM、Triton 内核等大型系统仓库开展性能优化时，善用 AI Agent 可以大幅缩短代码理解与假设验证周期，但前提是给 Agent 建立清晰的**上下文图谱**与**量化验证护栏**。

## 代码仓库图谱化

避免重复造轮子，尤其是对vllm这类超大代码仓库，agent使用grep效率低且容易漏


实践建议：把 vLLM / vLLM Ascend 代码仓 Harness Engineering 一下（GitHub 好几个代码图谱工具，比如 colbymchenry/codegraph、abhigyanpatwari/GitNexus ），更深入地理解代码变更涉及的代码图谱和依赖关系，修改后有 Impact 影响分析，以确保精准修改、实现。跟核心架构保持一致，尽可能复用已有的设计，最小改动原则，极简实现。


## 多agent编排

## 面向推理优化的 Agent 协作纪律

结合在 vLLM 与 FlagOS 优化项目中的实战经验，将 Agent 纳入工程迭代时重点坚持三条纪律：

1. **先建图谱再改代码**：对超大代码仓先建立调用关系与模块依赖索引（如 CodeGraph / GitNexus），坚持最小改动与复用上游既有设计，避免盲目 grep 漏改或重复造轮子；
2. **以 Roofline / SOL 上限与证据分级约束迭代**：每次单因素改动必须绑定明确的瓶颈归因、基线对比口径与正确性回归（如 GSM8K / Math500），防止局部 microbenchmark 收益误导端到端结论；
3. **显式沉淀负结果**：将“理论上可行但实测回退”的改动（例如替换特定 `shared_expert` 内核反而拖慢整步解码）记录为带触发条件的负结果案例，防止后续重复踩坑。
