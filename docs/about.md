---
title: 关于我 / 完整履历
---

# 辛佳（ZincIon）

**中国科学院大学**（杭州高等研究院 · 智能科学与技术学院）人工智能硕士在读，**东北大学**软件工程本科。当前聚焦 **AI Infra 与大模型推理性能优化**，关注 vLLM 推理引擎、Triton/CuTe-DSL 算子调优、CUDA Graph、投机解码与性能 Profiling。

> 正在寻找 **AI Infra 日常实习**（可实习 6 个月以上，一周到岗 5 天）。

---

## 教育经历

| 时间 | 院校与专业 | 备注 |
| :--- | :--- | :--- |
| `2025.09 - 2028.06` | **中国科学院大学** · 智能科学与技术学院 · 人工智能（硕士在读） | 杭州（杭高院） |
| `2021.09 - 2025.07` | **东北大学**（985 / 211）· 软件学院 · 软件工程（本科） | GPA `3.76`（专业前 23%），专业课均分 `90.04` |

---

## 开源与研究经历

### vLLM（[PR #73269](https://github.com/vllm-project/vllm/pull/73269)）— 已合并
补齐 **Qwen4-35B-A3B** 在 **SM89（TP=1）** 下的 CuTe-DSL Skinny GEMM 调优配置，测速清理 L2 缓存并完成消融验证，PR 公开基准 **ITL 中位数降低 2.79%**。详见 [项目复盘](/projects/qwen4-mtp-vllm-sm89)。

### vLLM-Omni（[PR #11418](https://github.com/vllm-project/vllm-omni/pull/11418)）— 已审核
为 **GLM-TTS** 等 3 款 TTS 模型接入 `/v1/audio/speech` 的 token 预算截断信号，并完成端到端功能与边界验证。

### LLVM / MLIR（[PR #255684](https://github.com/llvm/llvm-project/pull/255684) · [PR #255796](https://github.com/llvm/llvm-project/pull/255796)）— 审核中
修复 MLIR `linalg::splitReduction` 在动态维度（`ShapedType::kDynamic`）场景下的两处缺陷：将 init 操作数的动态输出维度透传至 `tensor.empty` / `bufferization.alloc_tensor`（Fixes `#251089`），并避免默认与 `inner_parallel` 路径对动态输入维度直接除以 `ratio` 导致非法负维度；补齐 `transform-op-split-reduction.mlir` 测试并通过 `mlir/test/Dialect/Linalg` 全量回归。

### vLLM-Ascend（[PR #21829](https://github.com/vllm-project/vllm-ascend/pull/21829)）— 审核中
修正 Qwen3.8-27B 单卡（`TP=1`）昇腾示例中的 `enable_flashcomm1` 误配问题，消除不支持配置组合导致的校验报错/告警并完成核验。

### RECAF｜ICASSP 2027（CCF-B）第一作者在投（`2026.07 - 2026.09`）
- **方向**：时空序列预测（海洋碳循环预测） · 开源仓库：[Zinc-ion/ReCAF](https://github.com/Zinc-ion/ReCAF)
- **方法**：提出骨干无关的两阶段气候态条件化框架 **ReCAF**（**FSD 频域调制 + SRRA 残差修正**），显式融入目标月气候态并保持因果无泄漏；
- **实验**：在五变量海洋碳数据上完成 **U-Net / FNO / SimVP / Swin / TIDE-Net** 五类骨干评测，三步预测 pCO2 RMSE 较纯异常 / 原始场平均降低 **`3.08%` / `7.86%`**。

---

## 专业技能

- **大模型推理与系统**：了解 **vLLM** 推理流程、**PagedAttention** 与 KV Cache 管理，知晓 TP、P/D 分离及 KV Cache 量化技术；
- **语言、算子与 Profiling**：熟悉 **Python、Triton、PyTorch**，能够使用 **Torch Profiler、nsys** 定位性能热点，开展吞吐、TTFT / TPOT 评测与端到端正确性验证；
- **工程优化方法论**：熟悉与 Agent 协作的推理优化工作流，以 **Skill、Roofline / SOL 上限建模** 与分级证据验证约束单因素迭代，并系统沉淀负结果案例；
- **软件工程与全栈基础**：熟悉 Java / SpringBoot / Redis / Nginx / Docker 容器化部署、Linux 监控与 Git 协作。

---

## 其他工程与实践经历

- **东软熙康 · EPAMS 环保公众监督系统**（`2024.05 - 2024.07`，沈阳）：基于 `SpringBoot + SpringCloud + MyBatis-Plus + Redis + Vue3 + Docker + Nginx` 实现全流程环保监督平台，负责 RESTful 接口、Redis 分布式 Token 鉴权、Nginx 负载均衡与容器编排，压测平均响应 `134ms`、错误率 `0%`。
- **THUCNews 新闻文本分类系统**：整合 10 类 `60,000` 条文本语料，对 RoBERTa 进行全参数微调（验证集 **F1 `0.9785`**、**准确率 `0.9786`**），并基于 Gradio 部署在线分类交互界面。

---

## 联系方式

- **GitHub**：[github.com/Zinc-ion](https://github.com/Zinc-ion)
- **学术邮箱**：`xinjia25@mails.ucas.ac.cn`
- **常用邮箱**：`zincion02@163.com`
- **个人说明**：为保护隐私，本公开主页未展示手机号；如需沟通实习或技术交流，欢迎直接邮件联系。
