---
title: "RECAF：面向海洋时空序列预测的两阶段气候态条件化框架（ICASSP 在投）"
badge: "AI4Science · ICASSP 在投"
period: "2026.07 - 2026.09"
date: 2026-09-23
metrics: "第一作者 · U-Net/FNO/SimVP/Swin/TIDE-Net 五类骨干 · pCO2 RMSE 平均降 3.08% / 7.86%"
summary: "提出骨干无关的两阶段气候态条件化框架 ReCAF（FSD 频域调制 + SRRA 残差修正），显式融入目标月气候态并保持因果无泄漏。"
tags:
  - "AI4Science"
  - "时空序列预测"
  - "物理海洋"
  - "ICASSP"
  - "FNO"
featured: false
order: 3
---
# RECAF：面向海洋时空序列预测的两阶段气候态条件化框架（ICASSP 在投）

> **研究定位**：AI4Science 物理海洋时空预测方向研究（**ICASSP 2027 · CCF-B 第一作者在投**）。ICASSP 采用单盲（Single-Anonymous）评审并允许公开项目代码与主页简介；为遵循学术规范，本页仅展示公开可披露的核心动机、框架思路与汇总评测结果，开源仓库见 [Zinc-ion/ReCAF](https://github.com/Zinc-ion/ReCAF)。

## 一、研究背景与核心问题

在海洋碳循环（如海表二氧化碳分压 $p\text{CO}_2$）等多变量时空序列预测中，传统深度时空模型通常在「直接预测原始物理场」或「仅预测去气候态后的距平场（Anomaly）」之间二选一：

- 直接预测原始场容易被强烈的季节性周期主导，弱化对跨月异常扰动的刻画；
- 纯距平预测虽剥离了周期背景，但丢弃了目标预测月份对应的气候态基准耦合信息。

## 二、两阶段气候态条件化框架（ReCAF）

提出**骨干无关（Backbone-Agnostic）**的两阶段气候态条件化框架 **ReCAF**，在严格保持**因果无泄漏（Causal & Leak-Free）**的前提下，显式将目标月份的气候态先验融入时空表征：

1. **FSD 频域调制（Frequency-Space Decomposition / Modulation）**：在频域对输入时空特征与目标月气候态信息进行耦合调制，区分低频季节背景与高频异常动态；
2. **SRRA 残差修正（Residual Refinement）**：在主干输出之上引入结构化残差修正模块，抑制多步外推过程中的误差累积。

## 三、跨五类主干网络评测结果

在五变量海洋碳循环数据集上，将 ReCAF 即插即用地接入 **U-Net、FNO、SimVP、Swin、TIDE-Net** 五类代表性时空骨干网络进行统一评测：

| 对比基线 | 三步预测 $p\text{CO}_2$ RMSE 变化 |
| :--- | :---: |
| 较纯距平（Anomaly-only）范式 | **平均降低 3.08%** |
| 较原始物理场（Raw-field）范式 | **平均降低 7.86%** |

::: info AI4Science 相关阅读
- [世界模型与物理海洋预测文献综述](/notes/ai4science/world-models-ocean-forecasting)
- [全球近岸海域酸化 4D 重构：数据质量排障与 v2 集成建模](/notes/ai4science/coastal-acidification-4d-v2)
:::
