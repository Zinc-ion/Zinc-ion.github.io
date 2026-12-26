---
title: "世界模型与物理海洋预测文献综述"
date: 2026-04-28
summary: "梳理世界模型与传统自回归时空预测的核心差异，串讲 World Models、Dreamer 系列、NeuralGCM（Nature）与卫星海表流场反演代表文献。"
tags:
  - "AI4Science"
  - "世界模型"
  - "海洋预测"
  - "NeuralGCM"
featured: false
order: 1
---
# 世界模型与物理海洋预测文献综述

### 世界模型与传统自回归预测的核心差异

在深度学习与时空预测（如物理海洋场预测）领域，世界模型相比于传统的端到端自回归预测，其核心突破在于：**它不只是把输出重新作为输入进行滚动，而是维护一个内部的物理与动力学状态，在这个隐状态空间上进行可控的演化，并允许外部强迫、边界条件、新观测的实时介入与修正。**

#### 一、 演化空间的本质区别

1. **传统自回归预测：在“观测/输出空间”中滚动**

传统的深度学习时序模型往往直接对观测变量（如海表温度 SST、海面高度 SSH、流速 u/v）进行迭代。

- **预测范式**：预测下一帧海洋场，并将预测结果反馈给模型，继续预测未来。
- **数学表达**：
- $\hat{x}_{t+1} = f(x_{t-k:t})$
- $\hat{x}_{t+2} = f(x_{t-k+1:t}, \hat{x}_{t+1})$
- **局限性**：它滚动的是显式的输出变量，容易积累误差，且难以在中间步骤灵活引入复杂的物理约束或外部强迫突变。

1. **世界模型：在“隐状态空间”中推进动力学**

世界模型强调在低维且连续的系统状态（State Space）上进行演化，此时的隐状态 $z_t$ 并非普通的神经网络特征图，而是被赋予了**系统当前物理状态**的含义。

- **预测范式**：先维护一个内部状态 $z_t$，并在外部强迫作用下推进动力学；只有在需要时，才从 $z_t$ 解码出可观测的物理量。
- **数学表达**：

  - 状态编码：
  - $z_t = \text{Encoder}(o_t)$
  - 动力学演化：
  - $z_{t+1} = \text{Dynamics}(z_t, a_t, F_t)$
  - 观测解码：
  - $\hat{o}_{t+1} = \text{Decoder}(z_{t+1})$
  - *(其中* $o_t$ *为观测值，*$F_t$ *为外部强迫/行动，*$\hat{o}_{t+1}$ *为预测的观测变量)*

#### 二、 物理海洋学场景下的深度映射

在海洋科学的复杂系统中，海洋绝不是一个封闭的“自我演化”系统。世界模型的隐状态推进完美契合了海洋动力学的需求：

1. **融合多源外部强迫 (External Forcings)**

状态 $z_t$ 在演化时，能够实时接收外部干预。这相当于在偏微分方程（PDEs）中引入源项与边界条件：

$$z_{t+1} = g(z_t, \tau_t, Q_t, B_t)$$

- $\tau_t$：海表风应力 (Wind Stress)
- $Q_t$：海气热通量 (Heat Flux)
- $B_t$：边界条件、潮汐、河流输入或地形约束

1. **隐式数据同化 (Implicit Data Assimilation)**

当获取到最新的 Argo 浮标、卫星遥感（SST/SSH）观测数据时，世界模型允许对当前的隐状态进行“修正”，这与传统海洋模式中的数据同化逻辑高度一致：

$$z_t^- \rightarrow z_t^+$$

即：先基于动力学预测一个先验状态（$z_t^-$），再利用实际观测修正为后验状态（$z_t^+$），进而继续往下推演。

#### 三、 总结：为何称之为“世界模型”？

普通的 RNN/LSTM/Transformer 虽然也拥有隐状态（Hidden States），但它们往往只是为了拟合数据分布。

更严格地说，**世界模型 = 可维护的系统内部状态 + 遵循动力学的时序演化 + 支持外部强迫与观测同化的更新机制。**

它更接近一个**“可学习的物理模拟器”**（Learnable Simulator），而不仅仅是一个“图像或数值预测器”。这也是它在反事实干预（Counterfactual Intervention）和精细化时空推演中具备巨大潜力的原因。


## 代表性文献

### Ha & Schmidhuber, 2018, *World Models*

这是现代深度学习语境下 “world model” 一词最常被引用的起点。它把模型拆成视觉压缩模块、时间动力学模块和控制器：先学环境的内部表示，再在模型“想象”的环境中训练策略。虽然并非海洋领域论文，但对于区分“世界模型”与普通端到端预测而言，这是必读奠基工作。

核心要点：

- VAE 如何压缩观测；
- RNN 如何在 latent space 中模拟未来；
- 为什么 world model 强调 “dream / imagination / rollout”；
- 它和普通 supervised prediction 的根本区别。


### Hafner et al., 2020, *Dream to Control: Learning Behaviors by Latent Imagination*, ICLR

Dreamer 是世界模型路线的经典代表。核心思想是：**不在观测空间直接滚动，而是在 compact latent space 中想象未来轨迹，再训练行为策略**，与“在隐状态上推进动力学”的思路高度一致。

核心要点：

- latent dynamics；
- recurrent state-space model；
- imagined trajectory；
- 世界模型如何服务于决策，而不只是单步预测。


### Hafner et al., 2025, *Mastering diverse control tasks through world models*, Nature

这是 DreamerV3 的 Nature 版本，将世界模型扩展到 150 多个任务并强调单一配置下的泛化能力。带来的两点启发：一是世界模型可以追求“跨任务泛化”，二是模型核心能力不止于单步预测，而是通过推演未来改善决策。


### Hafner et al., 2021, *Mastering Atari with Discrete World Models*, ICLR

这篇是 DreamerV2，重点在于**离散 latent representation**。它说明世界模型不必局限于连续物理变量空间滚动，也可以在抽象离散隐空间学习动态。落到海洋建模上，这引出一个关键问题：海洋世界模型的隐状态 $z_t$ 是否一定要显式对应 $T/S/u/v$，还是可以是某种可解释或半可解释的动力模态？


### Kochkov et al., 2024, *Neural general circulation models for weather and climate*, Nature

该工作很好地连接了“物理模式”与“AI 模型”：并非纯黑箱替代，而是将可微分大气动力求解器与机器学习组件耦合，兼顾天气预报、集合预报与气候模拟稳定性。对 PINN 与物理海洋建模而言，它代表了一种更成熟的混合路线：

> 不是用 AI 替代方程，而是让 AI 嵌入物理求解框架。


### Fablet et al., 2024, *Inversion of Sea Surface Currents From Satellite-Derived SST*, JAMES

这篇采用 4DVarNet 思路从卫星 SST 反演海表流，是“从观测恢复隐藏动力状态”的典型工作，与世界模型中的 `observation → latent state` 高度对应。核心问题在于：

> 如何从可观测变量 SST 推断不可直接观测的流速场。


### Cui et al., 2025, *Forecasting the eddying ocean with a deep neural network*, Nature Communications

这篇提出 WenHai，一个数据驱动、涡分辨率的全球海洋预报系统，是目前物理海洋 AI 预报中最具代表性的顶刊工作之一，可视为：

> 海洋领域的 GraphCast / Pangu-Weather 代表工作。


### Guo et al., 2025, *Data-driven global ocean modeling for seasonal to decadal prediction*, Science Advances

这篇提出 ORCA-DL，面向季节到年代际尺度的全球三维海洋预测。由于强调长时程自回归预测能力并聚焦 ENSO、海洋热浪与三维海洋结构，这篇工作已非常接近“海洋世界模型”范式，值得重点精读——它从短期预报迈向了：

> ocean dynamics emulator / long-term ocean simulator。


### Huang et al., 2025, *FuXi-Ocean: A Global Ocean Forecasting System with Sub-Daily Resolution*, NeurIPS 2025

FuXi-Ocean（NeurIPS 2025 Oral）提出了 6 小时分辨率、1/12° 涡分辨率、垂向覆盖至 1500 m 的全球海洋预报模型，已非常接近“带外部强迫的海洋状态空间预测模型”。该工作直接回应了一个核心问题：

> 仅包含“外部强迫输入 + 隐状态 + 输出”的结构，究竟仍属于端到端强预测器，还是已经具备严格意义上的世界模型特征？


### OceanBench, NeurIPS 2025

OceanBench 是面向数据驱动全球海洋预报的基准评测集，覆盖 1–10 天短期预报（包含 SSH、温度、盐度、流速等变量）。它的重要价值在于建立起 AI 海洋预报的标准评价体系，适合作为评测基准参考。


### Heimbach et al., 2025, *Crafting the Future: Machine Learning for Ocean Forecasting*, State of the Planet

一篇系统性综述，适合作为入门通读材料。文章梳理了机器学习进入海洋预报的演进脉络，并强调科学机器学习需要融合领域知识、可解释性、鲁棒性、多尺度多物理耦合与智能自动化。


## 六、推荐精读路线

**第一组：建立世界模型概念**

1. Ha & Schmidhuber 2018
2. Dreamer 2020
3. DreamerV3 2025
4. TD-MPC2 2024

**第二组：物理系统与混合求解建模**

1. FNO 2021
2. DeepONet 2021
3. NeuralGCM 2024

**第三组：地球系统 AI 预报演进**

1. GraphCast 2023
2. Pangu-Weather 2023
3. ClimaX 2023
4. Aurora 2025
5. Aardvark 2025

**第四组：聚焦物理海洋预报与基准**

1. 4DVarNet-SSH 2023
2. WenHai 2025
3. ORCA-DL 2025
4. FuXi-Ocean 2025
5. OceanBench 2025


## 七、阶段性综述框架与核心论点

调研主线可凝练为：

> **从 PINN 到 Ocean World Model：物理约束、数据同化与神经动力系统在物理海洋中的融合**

核心论点如下：

**PINN 解决的是“已知方程约束下的场重建与求解”；端到端深度学习解决的是“历史到未来的映射”；而海洋世界模型应进一步强调“可维护的海洋状态、可滚动的动力演化、可吸收新观测、可接入外部强迫、可开展情景干预与不确定性预报”。**

目前物理海洋领域的 WenHai、XiHe、ORCA-DL、FuXi-Ocean 已高度接近海洋世界模型，但整体上仍以强大的数据驱动预报器为主。严格意义上的 **Ocean World Model** 仍需进一步补齐以下能力：

- 显式或半显式的状态更新机制；
- 多源观测同化能力；
- 长期滚动稳定性；
- 多变量物理一致性；
- 对外部强迫的可控干预；
- 不确定性预报；
- 可解释的动力诊断（如涡旋、能量谱、热含量、混合层结构等）。

这也正是当前物理海洋 AI4Science 方向极具潜力的研究空白。
