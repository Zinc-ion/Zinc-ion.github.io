---
title: 医学领域 LLM 实践：Qwen-7B CoT 微调与 LightRAG 知识图谱问答
badge: LLM 应用与微调
period: 2025
date: 2025-05-15
metrics: QLoRA-4bit 单卡 24G 微调指令遵循 +13% · LightRAG 双通道检索 + 微调重排提升 MRR@5
summary: 整合本科毕业设计《基于检索增强生成的智能医疗问答模型研究与实现》与 Qwen-7B 医学 CoT 微调实践，涵盖知识图谱构建、重排模型定向微调与量化微调部署。
tags:
  - RAG
  - LightRAG
  - QLoRA
  - BGE-Reranker
  - 知识图谱
featured: false
order: 4
---

# 医学领域 LLM 实践：Qwen-7B CoT 微调与 LightRAG 知识图谱问答

本页汇集了我在本科高年级阶段围绕**垂直医学问答场景**开展的两项实践：一是基于 **LightRAG + 知识图谱** 的检索增强问答系统（本科毕业设计），二是基于 **QLoRA** 的 **Qwen-7B 医学思维链（CoT）微调**。

---

## 一、基于检索增强生成的智能医疗问答模型（本科毕设）

> 开源仓库：[Zinc-ion/RAG_Medical_QA](https://github.com/Zinc-ion/RAG_Medical_QA)

围绕医学问答对专业性与逻辑连贯性的高要求，结合 **LightRAG** 框架与**知识图谱**构建了「知识抽取 → 检索增强 → 可视化交互」三段式系统：

### 1. 知识图谱构建
- 通过 **ICL** 与 **CoT** 设计实体关系抽取提示词，细化医学实体类别，提升命名实体识别精度；
- 支持从医学文献及用户上传文档中自动抽取实体与关系，并清洗冗余、合并重复项，实现可持续增量更新的医学知识图谱。

### 2. 检索与重排链路优化
- **粗筛召回**：基于 Ollama 本地部署 `BGE-v1.5-zh-large` 生成向量索引，快速完成候选文档 **Top-60** 粗筛；
- **重排序精排**：引入 RoBERTa 架构的 `BGE-rerankerv2-m3` 对召回结果进行 **Top-10** 精排，弥补离线向量静态交互的局限；
- **重排模型定向微调**：借助 GLM-4 构建 **1,000 条** 含难负例（Hard Negatives）的「问题-正负例」数据对，对 `BGE-rerankerv2-m3` 进行定向微调，有效提升 **MRR@5**；
- **Local + Global 双通道检索**：同时结合局部细节（如具体药品名）与图谱宏观关联（如疾病并发症关系），动态注入 Prompt 提升答案专业性。

### 3. 系统可视化部署
- 基于 **Gradio** 搭建流式问答服务，结合 **Vue** 实现全局医学知识图谱的交互式可视化。

---

## 二、DeepSeek-R1-Distill-Qwen-7B 医学 CoT 微调

> 开源仓库：[Zinc-ion/R1-Distill_Qwen7B_QLoRA-4bit](https://github.com/Zinc-ion/R1-Distill_Qwen7B_QLoRA-4bit)

针对医学推理场景，基于 **LLaMA-Factory** 对 `DeepSeek-R1-Distill-Qwen-7B` 开展高效量化微调：

- **数据构建**：针对 `medical-o1-reasoning-SFT` 医学 CoT 数据集的 **25K** 条高质量语料进行清洗、去重并统一转换为 CoT 模板；
- **显存优化微调**：采用 **QLoRA-4bit** 量化方案，在单卡 **RTX 4090（24G）** 上实现 `batch_size = 32`、`seq_len = 2048` 的高效训练，通过超参搜索与 Loss 曲线监控保障稳定收敛；
- **评测与交互**：结合人工评审与 AI 抽样对 **100 条** 测试样本评估，指令遵循效果提升约 **13%**，并使用 **Streamlit** 封装实时医疗对话前端。
