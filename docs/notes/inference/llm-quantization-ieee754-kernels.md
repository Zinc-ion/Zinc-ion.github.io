---
title: "大模型低比特量化全景深挖：从 IEEE 754 位级编码、算法放缩到 Marlin 与 Block-wise FP8 内核"
date: 2026-12-28
summary: "从 IEEE 754 位级浮点编码与渐进下溢机制出发，完整拆解 FP32/BF16/FP16/FP8/FP4(E2M1) 数值谱系、对称与非对称放缩及主流 LLM 量化家族（QAT/PTQ/RTN/GPTQ/AWQ/SmoothQuant/FP8/NVFP4/KV FP8），深入 GEMM K-Tiling 乘法分配律、Marlin 加载期 Repack 与 SM89 Roofline 混合精度实战。"
tags:
  - "量化"
  - "IEEE 754"
  - "NVFP4"
  - "FP8"
  - "Marlin"
  - "AWQ"
  - "GPTQ"
  - "推理优化"
featured: false
order: 10
---

# 大模型低比特量化全景深挖：从 IEEE 754 位级编码、算法放缩到 Marlin 与 Block-wise FP8 内核

> **核心主线**：低比特量化绝不是简单的“截断位宽换显存”，而是**数值编码分布**、**离群值放缩粒度**与**GPU Tensor Core 执行流水**三者的系统性耦合。本文从 IEEE 754 位级编码与渐进下溢出发，完整手推 FP4 `E2M1` 全部 16 个刻度，梳理主流 LLM 量化算法谱系并给出可运行的数值验证脚本，随后深入 GEMM `K`-Tiling 乘法分配律与 Marlin Repack 硬件机制，最后以单卡部署 Qwen4-35B-A3B-FP8 的四精度协同实战收尾。

::: info 先理清三维概念边界：时机 · 算法与对象 · 执行内核
量化领域的众多术语彼此并非互斥替代，而是分属三个相互正交的工程维度：
1. **量化时机（When）**：**QAT**（Quantization-Aware Training，训练/微调期引入伪量化节点模拟误差）与 **PTQ**（Post-Training Quantization，训练完成后直接压缩权重；工业界推理部署占绝对主流，进一步分为依赖校准集的离线 PTQ 与加载期现算缩放因子的在线 PTQ）。
2. **算法与对象（What & How）**：按压缩对象分为 **W4A16**（仅压权重至 4-bit，激活留 16-bit，如 GPTQ / AWQ / NVFP4，专攻访存受限的 Decode）、**W8A8**（权重与激活双端压至 8-bit，如 SmoothQuant INT8 / FP8 PTPC / FP8 Block-wise，专攻算力受限的高并发与 Prefill）以及 **KV Cache 量化**（如 FP8 KV，压缩长上下文显存容量与 Attention 访存带宽）。
3. **执行内核（Execution Kernel）**：**`Marlin`**、**`CutlassFP8`** 等**不是量化算法**，而是针对特定位宽与内存排布极致优化的 GPU CUDA 执行引擎——例如 `Marlin` 既可以驱动 AWQ / GPTQ 产出的 INT4 权重，也可以直接执行在线压出的 NVFP4 权重。
:::

---

## 一、位级基石：从 IEEE 754 通用规则到 FP4 `E2M1` 完整推导

理解 FP8 与 FP4 量化为何在同等比特预算下显著优于均匀整数量化，必须回到 IEEE 754 浮点编码的位级结构。无论 32-bit 的 FP32 还是 4-bit 的 FP4，所有浮点格式均由三段位域顺序拼接：**1 位符号位 `S`**、**$k$ 位指数位 `E`**（决定动态范围）与 **$m$ 位尾数位 `M`**（决定数值精细度）。

![IEEE 754 浮点位宽谱系、FP4 E2M1 非均匀数轴与 NVFP4 两级放缩原理](/images/llm-quantization-ieee754-kernels/float-encoding-scaling.svg)

### 1. 通用公式与渐进下溢（Gradual Underflow）

二进制小数点后的第 $1, 2, \dots, m$ 位分别对应权重 $2^{-1}(0.5), 2^{-2}(0.25), \dots, 2^{-m}$。记尾数域的小数部分为 $\text{frac}(M) = \sum_{i=1}^{m} b_i \cdot 2^{-i}$，指数移码偏移量为 $\text{bias} = 2^{k-1} - 1$，IEEE 754 将有限实数严格划分为两类：

- **规格化数（Normalized，$E > 0$）**：采用二进制科学计数法，最高有效位恒为 `1`，因此编码中默认**省略隐含前导 `1.`**（白赚 1 bit 精度）：

$$x = (-1)^S \times \bigl(1 + \text{frac}(M)\bigr) \times 2^{E - \text{bias} }$$

- **非规格化数（Subnormal / Denormalized，$E = 0$）**：将隐含前导从 `1.` 降为 `0.`，并把真实指数**强行锁死在与 $E = 1$ 相同的 $2^{1 - \text{bias} }$**（而不是机械计算 $2^{0 - \text{bias} }$）：

$$x = (-1)^S \times \bigl(0 + \text{frac}(M)\bigr) \times 2^{1 - \text{bias} }$$

**为什么 `E = 0` 必须强行锁死指数为 $2^{1 - \text{bias} }$？对照 FP32 并用反证法立见分晓**：

| 编码类型 | FP32（`E8M23`, `bias = 127`） | FP4 `E2M1`（`bias = 1`） | 核心设计要点 |
| :--- | :--- | :--- | :--- |
| **非规格化（`E = 0`）** | `0.M` $\times 2^{1 - 127} = 2^{-126}$ | `0.M` $\times 2^{1 - 1} = 2^0$ | 指数强行锁死在 $2^{1 - \text{bias} }$，前导降为 `0.` |
| **最小规格化（`E = 1`）** | `1.M` $\times 2^{1 - 127} = 2^{-126}$ | `1.M` $\times 2^{1 - 1} = 2^0$ | 指数保持一致，尾数前导从 `0.` 跃迁至 `1.` |

假设在 `E2M1`（`bias = 1`）下，`E = 0` 机械套用 $2^{0 - \text{bias} } = 2^{-1} = 0.5$：
- 唯一非零非规格化编码 `0 00 1` 将算得 $0.5 \times 0.5 = 0.25$；
- 正数轴在零点附近会裂开为 `0.0 → 0.25 → (宽达 0.75 的断层空洞，彻底丢失 0.5) → 1.0 → 1.5`。

而遵循 IEEE 754 将 `E = 0` 指数锁死在 $2^{1 - \text{bias} } = 2^0 = 1$ 后，相邻数值依次为 `0.0 → 0.5 → 1.0 → 1.5 → 2.0`，在零点附近保持完全均匀的 `0.5` 步长无缝衔接——这正是计算机体系结构中著名的 **渐进下溢（Gradual Underflow）**。

### 2. 移码 $\text{bias} = 2^{k-1} - 1$ 的两大硬件设计动机

所有位宽的浮点移码均服从同一通用公式 $\text{bias} = 2^{k-1} - 1$：FP32（8 位指数）为 $2^7 - 1 = 127$、FP16（5 位）为 $15$、FP8 `E4M3`（4 位）为 $7$、FP4 `E2M1`（2 位）为 $1$。这背后藏着两条极精巧的硬件与数值考量：

1. **用移码替代补码，实现无符号字典序直接比大小**  
   指数需要同时表达极小负幂（$2^{-100}$）与极大正幂（$2^{+100}$）。若采用二进制补码存储，`-1` 编码为全 `1` 比特，按无符号整数视图反而大于 `+1`，硬件比较器必须拆字段译码；统一加上 `bias` 抬成无符号整数后，指数越大则无符号二进制越大——比较两个正浮点数时，硬件**直接当作普通无符号整数从左到右拍平比完**，显著简化比较电路。
2. **为何取 $2^{k-1} - 1$（如 `127`）而非正中点 $2^{k-1}$（如 `128`）**  
   以 FP32（8 位指数，编码 `0..255`）为例，扣除全 `0`（零与非规格化数）和全 `1`（`Inf / NaN`）后，规格化指数的可用编码为 `1..254`：
   - **选 `bias = 127`**：真实指数范围为 **`[-126, +127]`**（正指数比负指数多 1 格），从而严格保证**任意最小规格化正数 $2^{-126}$ 取倒数 $1/x = 2^{+126} \le 2^{+127}$ 绝不会上溢成 `Inf`**；
   - **若选 `bias = 128`**：真实指数变为 `[-127, +126]`（负指数多 1 格），最小规格化正数 $2^{-127}$ 取倒数得到 $2^{+127}$，立刻突破上界 $+126$ 触发上溢崩溃。

### 3. FP4 `E2M1` 全部 8 个正数编码逐位手算

`E2M1` 仅占 4 bit，总共只有 $2^4 = 16$ 种二进制组合：1 位符号 `S`、2 位指数 `E`（`bias = 1`）、1 位尾数 `M`（仅剩小数点后第一位 $2^{-1} = 0.5$）。

相比经典 IEEE 754，`E2M1` 做了一处关键的 AI 专用“魔改”：在 FP32 的 256 个指数里拿走全 `1`（`255`）留给 `Inf / NaN` 仅占 0.4% 编码空间；而 `E2M1` 仅有 4 个指数（`00, 01, 10, 11`），若把 `E = 11` 分配给 `Inf / NaN`，会白白浪费 **25%** 的宝贵编码且最大有限值跌至 `3.0`。大模型权重均为正常有限实数，无需在 4-bit 中表示无穷大或非数，因此 NVIDIA 与 OCP Microscaling 规范**直接取消 `E2M1` 的 `Inf / NaN`，将 `E = 11` 收回作正常规格化数**，换得 `4.0` 与 `6.0` 两个大刻度。

逐行代入 `S = 0` 的全部 8 个正数编码（注意 `E = 3` 减去 `bias = 1` 得真实指数 $2$，对应倍率 $2^2 = 4$）：

| 4-bit 编码 (`S E M`) | 数值类型 | 指数公式与倍率 | 尾数部分（前导 + $0.5M$） | 真实数值 | 相邻步长 |
| :---: | :--- | :--- | :--- | :---: | :---: |
| `0 00 0` | 非规格化 | 锁死 $2^{1 - 1} = 2^0 = 1$ | `0 + 0.0 = 0.0` | **`0.0`** | — |
| `0 00 1` | 非规格化 | 锁死 $2^{1 - 1} = 2^0 = 1$ | `0 + 0.5 = 0.5` | **`0.5`** | `0.5` |
| `0 01 0` | 规格化 | $2^{1 - 1} = 2^0 = 1$ | `1 + 0.0 = 1.0` | **`1.0`** | `0.5` |
| `0 01 1` | 规格化 | $2^{1 - 1} = 2^0 = 1$ | `1 + 0.5 = 1.5` | **`1.5`** | `0.5` |
| `0 10 0` | 规格化 | $2^{2 - 1} = 2^1 = 2$ | `1 + 0.0 = 1.0` | **`2.0`** | `0.5` |
| `0 10 1` | 规格化 | $2^{2 - 1} = 2^1 = 2$ | `1 + 0.5 = 1.5` | **`3.0`** | `1.0` |
| `0 11 0` | 规格化（收回 `E=11`） | $2^{3 - 1} = 2^2 = 4$ | `1 + 0.0 = 1.0` | **`4.0`** | `1.0` |
| `0 11 1` | 规格化（收回 `E=11`） | $2^{3 - 1} = 2^2 = 4$ | `1 + 0.5 = 1.5` | **`6.0`** | `2.0` |

将最高位 `S` 置为 `1` 得到 8 个对称负数 `{-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0}`，全部 16 个编码一个不多、一个不少。

观察最后一列的刻度间距，即可理解 FP4 为何天生克制均匀 INT4：
- **`[0, 2]` 区间**：步长仅 **`0.5`**，占正半轴全部 8 个刻度中的 **5 个**；
- **`[2, 4]` 区间**：步长放宽至 **`1.0`**；
- **`[4, 6]` 区间**：步长放宽至 **`2.0`**。

大模型权重近似服从零均值正态分布，约 90% 的数值紧密聚集在 0 附近。均匀 INT4 在零点与尾部消耗同等密度，导致大量近零权重产生粗糙量化误差；而 `E2M1` 的非均匀对数刻度天然把分辨率集中在 0 附近、同时靠尾部稀疏刻度兜住大值，与权重统计分布高度同构。

### 4. 大模型全谱系浮点精度对比

将上述位级规则横向铺开，即可用“指数管范围、尾数管精度、窄位宽回收特殊值”三条规律贯通全部主流浮点格式：

| 格式 | 位宽划分 (`S-E-M`) | `bias` | 最大有限值 | `Inf / NaN` 编码约定 | 典型职责与工程特性 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **FP32** | `1 - 8 - 23` | `127` | $\approx 3.4 \times 10^{38}$ | 标准完整 `Inf / NaN` | 最高精度与宽范围；GEMM 外层累加器、主权重与全局 Scale 标配 |
| **BF16** | `1 - 8 - 7` | `127` | $\approx 3.4 \times 10^{38}$ | 标准完整 `Inf / NaN` | 保留与 FP32 同宽的 8 位指数，极不易上溢；大模型训练与默认推理主力 |
| **FP16** | `1 - 5 - 10` | `15` | `65,504` | 标准完整 `Inf / NaN` | 尾数比 BF16 细 3 bit，但动态范围窄，易遇激活尖峰上溢（训练常需 Loss Scaling） |
| **FP8 `E5M2`** | `1 - 5 - 2` | `15` | `57,344` | 标准完整 `Inf / NaN` | 与 FP16 同宽指数位，范围优先于尾数精细度；**反向传播梯度主力** |
| **FP8 `E4M3`** | `1 - 4 - 3` | `7` | **`448`** | **无 `Inf`，仅留 1 组 `NaN`**（`S 1111 111`） | 收回 `E=1111` 的大部分编码扩充有限上限（240 → 448）；**前向权重、激活与 KV Cache 主力** |
| **FP4 `E2M1`** | `1 - 2 - 1` | `1` | **`6.0`** | **完全取消 `Inf / NaN`** | 16 个非均匀刻度；自身动态范围极窄，必须靠超细粒度多级放缩（如 NVFP4 `G=16`）撑起动态范围 |

---

## 二、放缩数学、离群值治理与主流 LLM 量化家族图谱

低比特格式的原生表达区间极小（INT8 为 `[-127, 127]`，FP8 `E4M3` 为 `[-448, 448]`，FP4 `E2M1` 仅为 `[-6, 6]`）。所有量化算法的核心数学任务，就是设计恰当的**放缩（Scaling）与分布平滑策略**，在有限离散网格内最大限度保住矩阵乘积的数值精度。

### 1. 对称放缩与非对称放缩

几乎全部标量量化方案均归结为以下两套基础映射公式：

1. **对称放缩（Symmetric Quantization，无零点）**：假设组内数值关于 0 近似对称，直接以最大绝对值对齐最大正刻度 $q_{\max}$（如 INT8 取 `127`，FP8 `E4M3` 取 `448`，FP4 `E2M1` 取 `6.0`），是 **FP8 / NVFP4 / INT8** 的绝对主流：

$$s = \frac{\max(|W|)}{q_{\max} }, \qquad q = \text{round}\!\left(\frac{W}{s}\right), \qquad \hat{W} = q \cdot s$$

2. **非对称放缩（Asymmetric Quantization，带零点 `zero_point`）**：当局部权重的分布明显偏离原点（例如全部落在 `[-0.1, +0.9]`）时，对称放缩会闲置近半负半轴刻度。引入区间极值 $w_{\min}, w_{\max}$ 与整数零点偏移 $z$ 后，可将全部离散刻度拉满整个值域（常见于 **INT4 AWQ / GPTQ**）：

$$s = \frac{w_{\max} - w_{\min} }{q_{\max} - q_{\min} }, \qquad q = \text{round}\!\left(\frac{W}{s}\right) + z, \qquad \hat{W} = (q - z) \cdot s$$

在 GPU 寄存器中，非对称反量化可重写为 $\hat{W} = q \cdot s + (-z \cdot s)$，单条 FMA 指令即可完成平移与缩放。

### 2. 离群值（Outlier）灾难与放缩粒度演进

Transformer 权重与激活中普遍存在少量幅值高出主体 10–100 倍的**离群值（Outlier）**。举例而言，若某组内 99% 的权重处于 `[-0.1, +0.1]`，仅混入 1 个幅值为 `10.0` 的尖峰：
- 整组共用单一 FP4 缩放因子时，$s = 10.0 / 6.0 \approx 1.67$；
- 其余 99% 的正常小权重除以 `1.67` 后全落在 `[-0.06, +0.06]`，远低于最小非零刻度 `0.5`，舍入后**集体归零**，输出分布瞬间崩塌。

为了制服离群值，业界沿两条路线持续演进：**一是把放缩分组切得越来越细**，把单个离群值的“污染半径”锁死在极小窗口内；**二是通过数学等价变换把难点转移或保护起来**：

- **放缩粒度演进**：
  - `Per-Tensor`（整张矩阵 1 个 `scale`）：最省开销，但最脆弱；
  - `Per-Channel / Per-Token (PTPC)`（每行/每列 1 个 `scale`）：W8A8 常见基线；
  - `Per-Group (G = 128)`：沿 `K` 维每 128 元素配 1 组 FP16 `scale`（AWQ / GPTQ 主流，均摊约 `4.25 bit`）；
  - `Block-wise [128, 128]`：权重按 `128 × 128` 二维块、激活沿 `K` 维按 `1 × 128` 分段配 FP32 `scale`（DeepSeek-V3 / Qwen4 MoE 工业标准）；
  - **`NVFP4` 超细粒度两级放缩（`G = 16`）**：直接切细到每 16 个连续权重配 1 个 FP8 `scale`，将单个离群值的影响严格限制在 16 个元素以内。
- **数学等价变换（AWQ 与 SmoothQuant 的灵魂）**：
  - **AWQ（W4A16）**：核心发现是权重本身是否重要取决于**对应输入激活的幅值**。在离线校准集上识别出激活幅值最大的前 1% 显著通道，对这些通道施加等价缩放 $(X \cdot \text{diag}(s)^{-1}) \cdot (\text{diag}(s) \cdot W)$——放大关键通道权重使其在量化网格中占据更高有效位数，同时把 $s^{-1}$ 融进前一层 RMSNorm / 线性层，推理期零额外开销；
  - **SmoothQuant（W8A8 INT8）**：激活中极少数通道常出现剧烈尖峰导致 INT8 激活量化崩盘，而权重分布相对平坦；通过逐通道平滑因子 $s_j = \max(|X_j|)^{\alpha} / \max(|W_j|)^{1-\alpha}$（常取 $\alpha = 0.5$）执行 $(X / s) \cdot (s W)$，把激活的离群量化难度均匀分摊一半给权重，使双端同时满足 INT8 精度要求。

### 3. NVFP4 两级放缩公式、数值手算与显存账本精算

#### ① 单组 `G = 16` 直观算例与为何必须两级放缩

先看单组 16 个连续权重的直观压缩过程：设组内权重为 `[0.12, -0.06, 0.03, ..., 0.09]`，组内最大绝对值为 `0.12`。直接塞进 `E2M1` 连最小非零刻度 `0.5` 都够不着；除以局部缩放因子 $s = 0.12 / 6.0 = 0.02$ 后：
- `0.12 / 0.02 = 6.0` → 精确落位 `E2M1` 刻度 **`6.0`**；
- `-0.06 / 0.02 = -3.0` → 精确落位 **`-3.0`**；
- `0.03 / 0.02 = 1.5` → 精确落位 **`1.5`**。

但这里藏着一个致命边界：**如果整张权重矩阵的整体幅值非常小（例如处于 `1e-4` 量级）**，那么 `0.00012 / 6.0 = 2e-5`。而局部 `s_block` 采用 **FP8 `E4M3`** 存储，其最小规格化正数高达 $2^{1 - 7} = 2^{-6} = 0.015625$（即便算上最小非规格化数也仅 $2^{-9} \approx 1.95 \times 10^{-3}$）——单级 FP8 `s_block` 会**直接下溢成 `0`**，整块权重灰飞烟灭！

因此 NVFP4 在模型加载期采用**两级放缩（Two-Level Scaling）**：

1. **第一级：全局 FP32 缩放因子 $s_{\text{global} }$**（全张量仅 1 个 4 字节标量），先把整张权重矩阵的幅值锚定拉升至 `FP8(448) × FP4(6) = 2,688` 的满量程区间，彻底消除局部 FP8 下溢风险：

$$s_{\text{global} } = \frac{\max(|W|)}{448 \times 6}, \qquad W' = \frac{W}{s_{\text{global} } }$$

2. **第二级：沿 `K` 维每 `G = 16` 元素配 1 个 FP8 `E4M3` 缩放因子 $s_{\text{block} }$**：

$$s_{\text{block} } = \text{FP8}_{\text{E4M3} }\!\left(\frac{\max(|W'_{16}|)}{6.0}\right), \qquad q = \text{round}_{\text{E2M1} }\!\left(\frac{W'_{16} }{s_{\text{block} } }\right)$$

3. **反量化还原与均摊位宽**：每 2 个 4-bit 权重打包进 1 个 `uint8` 字节，推理期按 $\hat{W} = s_{\text{global} } \cdot s_{\text{block} } \cdot q$ 还原。每 16 个权重总计消耗 `16 × 4 + 8 = 72 bit`，均摊位宽精确为：

$$\text{Bits per Weight} = 4 + \frac{8}{16} = \mathbf{4.5\text{ bit} }$$

#### ② 精准核对 `248,320 × 2,048` 权重矩阵显存账本

以典型大词表 `lm_head`（`248,320 × 2,048 = 508,559,360` 参数）精确核算不同格式的字节占用：

- **原版 BF16（16 bit）**：$508.56\text{M} \times 2\text{ B} = \mathbf{1,017.12\text{ MB} }$；
- **FP8 PTPC（8 bit + Per-Channel FP32 Scale）**：$508.56\text{M} \times 1\text{ B} + 248,320 \times 4\text{ B} = 508.56 + 0.99 = \mathbf{509.55\text{ MB} }$（压缩 `2.00×`）；
- **NVFP4（4.5 bit 两级放缩）**：
  - 4-bit 权重本体：$508.56\text{M} \times 0.5\text{ B} = \mathbf{254.28\text{ MB} }$；
  - `G = 16` FP8 `s_block`：$(508.56\text{M} / 16) \times 1\text{ B} = \mathbf{31.78\text{ MB} }$；
  - 全局 FP32 `s_global`：`4 B`（可忽略）；
  - **合计 = `286.06 MB`**——相对原版 BF16 压缩 **`3.56×`**（$16 / 4.5 \approx 3.556$），相对 FP8 PTPC 体积继续缩减约 **`1.78×`**。

#### ③ 可运行验证脚本：INT4 vs FP4 `E2M1` vs NVFP4 两级放缩精度对比

下面这段独立 Python / PyTorch 脚本直接对标准正态权重矩阵执行 **INT4 (`G=128`)**、**单级 FP4**（模拟 `1e-4` 极小幅值下溢灾难）与 **NVFP4 两级放缩 (`G=16`)** 的模拟量化，并输出余弦相似度与信噪比（SQNR）：

```python
import torch
import torch.nn.functional as F

# FP4 E2M1 全部 8 个非负刻度（含非规格化 0.5 与收回 E=11 得到的 4.0, 6.0）
E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

def quantize_to_e2m1(x: torch.Tensor) -> torch.Tensor:
    sign = torch.sign(x)
    abs_x = x.abs().clamp(max=6.0)
    # 找最近的 E2M1 非均匀正刻度
    idx = (abs_x.unsqueeze(-1) - E2M1_POS.to(x.device)).abs().argmin(dim=-1)
    return sign * E2M1_POS.to(x.device)[idx]

def fake_fp8_e4m3_cast(x: torch.Tensor) -> torch.Tensor:
    # 模拟 FP8 E4M3 动态范围与最小非规格化下界 (2^-9 ≈ 1.95e-3)
    x_clamped = x.clamp(-448.0, 448.0)
    if hasattr(torch, "float8_e4m3fn"):
        return x_clamped.to(torch.float8_e4m3fn).to(torch.float32)
    return torch.where(x_clamped.abs() < 2.0**-9, torch.zeros_like(x_clamped), x_clamped)

def sim_fp4_single_level(w: torch.Tensor, group_size: int = 16) -> torch.Tensor:
    """对照：不设一级全局 s_global，直接用 FP8 E4M3 存局部分块 scale（低幅值权重将直接下溢归零）"""
    orig_shape = w.shape
    w_g = w.reshape(-1, group_size)
    s_block = fake_fp8_e4m3_cast(w_g.abs().max(dim=-1, keepdim=True).values / 6.0)
    q = quantize_to_e2m1(w_g / s_block.clamp(min=1e-12))
    return (q * s_block).reshape(orig_shape)

def sim_nvfp4_two_level(w: torch.Tensor, group_size: int = 16) -> torch.Tensor:
    orig_shape = w.shape
    w_g = w.reshape(-1, group_size)
    # 一级全局 FP32 放缩：抬升至 FP8(448) * FP4(6) = 2688 满量程
    s_global = w_g.abs().max() / (448.0 * 6.0)
    w_scaled = w_g / s_global.clamp(min=1e-12)
    # 二级分块 FP8 E4M3 放缩 (G=16)
    s_block = fake_fp8_e4m3_cast(w_scaled.abs().max(dim=-1, keepdim=True).values / 6.0)
    q = quantize_to_e2m1(w_scaled / s_block.clamp(min=1e-12))
    return (q * s_block * s_global).reshape(orig_shape)

def sim_int4_sym(w: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    orig_shape = w.shape
    w_g = w.reshape(-1, group_size)
    scale = w_g.abs().max(dim=-1, keepdim=True).values / 7.0
    q = torch.round(w_g / scale.clamp(min=1e-12)).clamp(-7, 7)
    return (q * scale).reshape(orig_shape)

if __name__ == "__main__":
    torch.manual_seed(42)
    # 模拟低幅值权重矩阵 (标准差 1e-4)，直接验证单级 FP8 下溢 vs NVFP4 两级放缩
    w = torch.randn(1024, 2048) * 1e-4
    w_int4 = sim_int4_sym(w, group_size=128)
    w_fp4_single = sim_fp4_single_level(w, group_size=16)
    w_nvfp4 = sim_nvfp4_two_level(w, group_size=16)

    for name, w_hat in [
        ("INT4 Sym (G=128)", w_int4),
        ("FP4 Single-Level (G=16)", w_fp4_single),
        ("NVFP4 Two-Level (G=16)", w_nvfp4),
    ]:
        denom = w.norm() * w_hat.norm()
        cos = (w.flatten().dot(w_hat.flatten()) / denom).item() if denom > 0 else 0.0
        err_pow = (w - w_hat).pow(2).sum().clamp(min=1e-30)
        sqnr = 10.0 * torch.log10(w.pow(2).sum() / err_pow).item()
        print(f"{name:24s} | cosine={cos:.6f} | SQNR={sqnr:.2f} dB")
```

实测可见，即便权重幅值缩至 `1e-4` 量级，NVFP4 靠一级 `s_global` 完全规避 FP8 scale 下溢，并借助非均匀 `E2M1` + `G = 16` 超细分组把余弦相似度稳稳推至 **`0.995+`**，显著高于均匀 `INT4 (G=128)`。

### 4. 主流 LLM 量化全景对比表

| 名称 | 维度分类 | 精度形态 | 放缩与离群值治理核心机制 | 典型适用场景与工程特性 |
| :--- | :--- | :--- | :--- | :--- |
| **QAT** | 训练期量化 | 任意低比特 | 训练/微调前向插入伪量化节点、反向直通估计（STE），让权重主动适应量化误差 | 官方原生低精度出厂模型；精度上限最高，但重训算力成本最高 |
| **PTQ** | 训练后量化 | 任意低比特 | 固定已训练权重，离线校准或加载期直接压缩；涵盖下方绝大多数推理量化方案 | 生产部署占 99%，零训练成本 |
| **RTN** | 在线 PTQ | INT4 / FP8 / FP4 | Round-To-Nearest，直接按最大绝对值算 `scale` 就近取整，无需校准集 | 均匀 INT4 下掉点惨重；但 **NVFP4 靠非均匀 `E2M1` + `G=16`，在线 RTN 即高精度** |
| **GPTQ** | W4A16 离线 PTQ | INT4 (`G=128`) | 逐列量化权重；每压完一列，基于二阶海森矩阵（Hessian）逆矩阵算出量化误差并**补偿更新尚未量化的剩余列** | 经典高精度 INT4 权重量化；离线校准偏慢，略依赖校准集分布 |
| **AWQ** | W4A16 离线 PTQ | INT4 (`G=128`) | **按激活显著性而非权重大小选通道**：找出激活最大的前 1% 重要通道，量化前对权重等价放大 $s$（激活除以 $s$ 抵消）保护关键权重 | 工业界最流行 INT4 方案；泛化稳健、不挑校准集、压缩快 |
| **SmoothQuant** | W8A8 离线 PTQ | INT8 × INT8 | 针对激活中少数通道飙出超大离群值导致 INT8 失效的问题，通过 $(X / s) \cdot (s W)$ **把激活量化难度平滑分摊给权重** | A100 等无原生 FP8 硬件上跑 W8A8 算力加速 |
| **FP8 PTPC** | W8A8 在线/静态 | FP8 `E4M3` | 权重离线按输出通道 `w_scale[n]`、激活在线按 token `a_scale[m]` 放缩；GEMM 尾声统一乘 1 次 scale | 核内调度极轻、原生跑 SM89/SM90 FP8 Tensor Core；高并发吞吐高，单并发带宽弱于 NVFP4 |
| **FP8 Block-wise** | W8A8 细粒度 | FP8 `E4M3` `[128,128]` | 权重切 `128×128` 块、激活沿 `K` 维按 `1×128` 动态放缩；GEMM 主循环逐 K-tile 乘 scale 并入 FP32 累加器 | **DeepSeek-V3 / Qwen4 MoE 主力格式**；兼得原生 FP8 `2×` 算力与极高长向量精度 |
| **NF4 (QLoRA)** | W4A16 离线 | 4-bit NormalFloat | 按标准正态分布 $N(0, 1)$ 的等概率分位数定制 16 个非均匀查表刻度，使每箱期望权重数相等 | 消费卡 QLoRA 微调省显存；依赖查表反量化，非硬件原生浮点格式 |
| **NVFP4** | W4A16 / 原生 W4A4 | FP4 `E2M1` + FP8 `G=16` | 非均匀 `E2M1` + 全局 FP32 × 分块 FP8 `G=16` 两级放缩，均摊 `4.5 bit` | SM89/SM90 走 **Marlin W4A16** 主打单并发带宽；Blackwell（SM100/SM120）支持硬件原生块缩放 FP4 算力 |
| **MXFP4** | OCP 开放标准 | FP4 `E2M1` + UE8M0 `G=32` | OCP Microscaling 开放标准：每 **32** 元素共享 1 个纯 8-bit 指数缩放因子（`UE8M0`，无尾数），均摊 `4.25 bit` | Blackwell SM100 原生支持；Scale 元数据略省，但因 `G=32` 且无尾数，抗离群值略弱于 NVFP4 |
| **FP8 KV Cache** | 缓存量化 | FP8 `E4M3` | 将新生成 token 的 K/V 按层/头放缩存为 1 字节 FP8，Decode 在 Attention 核内读取并反量化参与点积 | 长上下文单卡部署刚需：KV 显存容量翻倍、历史 KV 搬运带宽减半 |
| **Marlin** | **CUDA 执行内核** | 专攻 W4A16 执行 | **不是量化算法！** 加载期将 W4 权重与 scale 按 `mma.sync` 线程槽位预重排（Repack），推理期寄存器原地位运算解包 | SM80/SM89/SM90 跑 AWQ / GPTQ / **NVFP4** 的核心高性能 GPU 引擎 |

---

## 三、硬件算力与执行内核：Tensor Core、K-Tiling 与 Marlin Repack

算法侧压缩了比特数，并不自动等于端到端吞吐翻倍——最终收益由**硬件 Tensor Core 数据通路**、**Roofline 算术强度区间**以及**CUDA 内核访存/解包流水线**共同决定。

![低比特量化 GPU 执行内核与 SM89 Roofline 选型对照](/images/llm-quantization-ieee754-kernels/quant-kernel-roofline.svg)

### 1. Tensor Core 共享可重构数据通路与 SM89 算力边界

架构分析中常见的一个误解，是以为 BF16 与 FP8 各自占据 GPU 硅片上两套互不相关的独立电路。实际上，NVIDIA Tensor Core 采用的是**共享可重构数据通路（Shared / Reconfigurable Datapath）**——类似于 CPU 的 SIMD 矢量单元（如 AVX-512），同一乘加阵列在执行 16-bit（BF16 / FP16）与 8-bit（FP8）指令时复用底层算术电路。由于 FP8 位宽减半且尾数仅 2–3 bit，硬件在一个时钟周期内可将通路切分复用，并行吞吐 **2 倍数量的乘加运算（FMA）**（但同一周期内该 Tensor Core 只能执行其中一种精度指令）。

以 **SM89（Ada Lovelace，RTX 4090，4th-Gen Tensor Core）** 为例，其物理上限划定了清晰的量化边界：
- **BF16 / FP16 稠密峰值（FP32 累加）**：`165 TFLOPS`（`1×` 基准）；
- **原生 FP8 稠密峰值**：`330 TFLOPS`（`2×` 算力翻倍）；
- **GDDR6X 物理显存带宽**：`1,008 GB/s`；
- **无原生 FP4 硬件通路**：SM89 指令集不包含 4-bit Tensor Core 矩阵乘（原生硬件块缩放 FP4 直到第 5 代 Tensor Core 的 Blackwell SM100 / SM120 才落地），因此在 4090 上跑 NVFP4 必须采用 **W4A16**——显存搬运 4.5-bit 权重，在寄存器内反量化回 BF16，再喂给 `1×` 算力的 BF16 Tensor Core。

### 2. Roofline 选型决策与 `draft lm_head` 实测对照

在推理引擎（如 vLLM）中，所有并发请求的 token 会被拍扁拼成一个 `[M, hidden_size]` 的二维矩阵送入线性层，因此 **`M` 统一表示本次前向传入的总 token 数**：无投机时 `M = 并发数 C`；开启投机步数 `K` 的 MTP 后，Target 验证阶段为 `M = C × (K + 1)`（单并发 `K=3` 时 `M=4`、`K=6` 时 `M=7`），而单并发 Draft 逐词自回归阶段为 `M = 1`。

SM89 上 BF16 与 FP8 的 Roofline 算术强度拐点分别位于约 `165` 与 `330 FLOPs/Byte`：
- **低并发 Decode（`M = 1 / 4`，Memory-Bound）**：算术强度远低于硬件拐点，核心瓶口是 GDDR6X 字节搬运，原生 FP8 的 `2×` 算力无用武之地。首选 **W4A16 NVFP4（`Marlin`）** 用 `4.5 bit` 极限砍字节；
- **高并发 Decode / 长上下文 Prefill（大 `M`，Compute-Bound）**：权重高度复用、算术强度跃过拐点，W4A16 会撞上 `165 TFLOPS` 的 BF16 天花板；此时切换 **W8A8 原生 FP8（`CutlassFP8` / Block-wise FP8）** 即可兑现 `330 TFLOPS` 的 `2×` 算力红利。

在单张 RTX 4090 上对单并发 `M = 1` 的 `draft lm_head`（`[248,320, 2,048]`）所做的独立单算子控制变量微基准实测（端到端 Formal Trace 中原生单次均值约 `1.062 ms`、3 次合计 `3.19 ms`），直接印证了上述规律：

| 方案配置 | 权重显存占用 | 单次 `M=1` 耗时 | 相对提速 | 实测归因与关键细节 |
| :--- | :---: | :---: | :---: | :--- |
| **原版 BF16**（cuBLAS `gemvx`） | `1,017.1 MB` | `1.089 ms` | `1.00×` | 完整搬运 1 GB 权重，直接打满 GDDR6X 带宽上限 |
| **FP8 PTPC**（W8A8 `CutlassFP8`） | `509.6 MB` | `0.648 ms` | `1.68×` | 权重搬运量仍达 NVFP4 的 **~1.8×**，且额外多跑一次激活 BF16→FP8 动态量化核，`2×` 算力闲置 |
| **NVFP4 全词表**（W4A16 `Marlin`） | `286.1 MB` | `0.367 ms` | `2.97×` | 4.5-bit 权重压缩 + 激活直用 BF16 免量化，余弦相似度 `0.9955` |
| **NVFP4 + 128K 词表裁剪**（`Marlin`） | `151.0 MB` | **`0.165 ms`** | **`6.60×`** | 叠加 BPE 短词表裁剪与图内 `index_select`，实测有效带宽 **`915 GB/s`**（90.8% 物理上限） |

### 3. GEMM 三段式与 K-Tiling 乘法分配律：PTPC vs Block-wise `[128, 128]`

理解 PTPC 与 Block-wise FP8 在内核源码层的核心分歧，只需将 **GEMM 三段式结构** 与 **乘法分配律** 结合起来看。

计算矩阵乘 $C[M, N] = A[M, K] \cdot B[N, K]^T$ 时，单个输出元素 $C[m, n]$ 本质上是沿规约维 $K$（如 $K = 2048$）做长度为 2048 的点积累加：

$$C[m, n] = a_{m, 0} b_{n, 0} + a_{m, 1} b_{n, 1} + \dots + a_{m, 2047} b_{n, 2047}$$

受限于片上 SRAM 与寄存器容量，GPU 矩阵乘核固定按三段流水组织：
1. **Prologue（序幕）**：计算 CTA 坐标、准备全局内存指针与片上清零累加器；
2. **Mainloop（主循环，即 `K`-Tiling）**：将 $K = 2048$ 切为 16 段长度为 `128` 的 K-tile，循环 16 趟搬入片上并驱动 Tensor Core 累加部分和；
3. **Epilogue（尾声）**：全部 16 趟 `K`-tile 累加完毕，在将最终累加结果写回 DRAM 之前顺手执行后处理（乘缩放系数、加偏置、激活函数、FP32 转回 BF16）。

把乘法分配律直接套入这 16 趟 `K`-Tiling 循环，两种 FP8 核的差异一目了然：

- **PTPC（`CutlassFP8`）**：整条 $K = 2048$ 共用同一个激活缩放因子 $s_a[m]$ 与权重缩放因子 $s_w[n]$，可提公因式到括号外：

$$C[m, n] \approx \left(\sum_{t=0}^{15} \text{MMA}_{\text{FP8} }(Q_{A, t},\; Q_{B, t})\right) \cdot s_a[m] \cdot s_w[n]$$

  因此 **Mainloop 16 趟内循环完全无需理会 scale**，待整条 $K$ 维累加结束后在 **Epilogue 统一乘 1 次** `a_scale[m] * w_scale[n]` 即可。

- **Block-wise `[128, 128]`（DeepSeek-V3 / Qwen4 MoE）**：沿 $K$ 维每走 `128` 步，缩放因子 $s_a[m, t]$ 与 $s_w[n, t]$ 都在变化，**根本提不到括号外**：

$$C[m, n] \approx \sum_{t=0}^{15} \text{MMA}_{\text{FP8} }(Q_{A, t},\; Q_{B, t}) \cdot s_a[m, t] \cdot s_w[n, t]$$

  因此 **必须在 Mainloop 内循环中，每完成一个 `128` 宽度的 FP8 Tensor Core MMA Tile，立刻乘以当前块缩放系数 `a_scale[k_blk] * w_scale[k_blk]` 并归并进外层 FP32 累加器**。

下面对比两者的内核执行骨架：

```python
# ==================== 路径 1：FP8 PTPC (CutlassFP8) ====================
# 整条 K 维共享单一 scale：Mainloop 零缩放开销，Epilogue 统一乘 1 次
acc_fp32 = zeros_tile()
for k_blk in range(K // 128):                          # 16 趟 K-tile 主循环
    q_a, q_b = load_fp8_tiles(k_blk)
    acc_fp32 += tensor_core_fp8_mma(q_a, q_b)          # 内循环完全不管 scale

# Epilogue（尾声）：整条 K 维累加结束后统一乘 1 次标量缩放再写回 BF16
out_bf16 = cast_bf16(acc_fp32 * (a_scale[m] * w_scale[n]))
store_dram(out_bf16)


# ==================== 路径 2：FP8 Block-wise [128, 128] (MoE 主干) ====================
# 沿 K 维每 128 步 scale 独立变化：必须在 Mainloop 内循环逐块缩放再归并外层 FP32 累加器
acc_outer_fp32 = zeros_tile()
for k_blk in range(K // 128):                          # 每段 128 元素独立一个 scale
    q_a, q_b = load_fp8_tiles(k_blk)
    tile_partial = tensor_core_fp8_mma(q_a, q_b)       # 算完当前 128 K-tile 局部和
    block_scale = a_scale[m, k_blk] * w_scale[n, k_blk]
    acc_outer_fp32 += tile_partial * block_scale       # 立刻乘当前块 scale 并累加进外层 FP32 总账

# Epilogue（尾声）：类型转换写回 DRAM
store_dram(cast_bf16(acc_outer_fp32))
```

这种每 128 步在 CUDA Core 侧归并进标准 IEEE 754 FP32 外层累加器的设计，还顺带规避了 Ada / Hopper FP8 Tensor Core 内部低位宽累加器（有效尾数不足完整 FP32）在长 $K$ 维连续累加时的精度漂移。

**与融合量化算子的协同**：Block-wise FP8 需要为激活沿 `K` 维按 `1 × 128` 实时计算 `a_scale` 并压成 FP8。若先写回 BF16 激活再单起量化核，会平白多出一次全局显存往返。因此 vLLM 在 MoE 中间层引入了融合核 **`vllm::silu_and_mul_per_block_quant_kernel`**——在片上算完 `SiLU(gate) * up` 后直接原地完成 `1 × 128` 最大绝对值归约与 FP8 量化落盘，紧接着喂给 `w2` 矩阵乘。在单并发 40 层 MoE 的实际 Profiler Trace 中，该融合核单步总耗时仅 **`0.083 ms`**，几乎彻底抹平动态激活量化成本。

### 4. Marlin 内核揭秘：Bank Conflict、加载期 Repack 与延迟隐藏

W4A16 量化若仅做朴素解包实现，片上重排与共享内存冲突很容易吞掉近半带宽。**Marlin** 能在 RTX 4090 上将 4.5-bit NVFP4 的有效显存带宽榨至 **`915 GB/s`**（超物理峰值 90%），依赖两项紧扣硬件微架构的核心技巧：

1. **Shared Memory 32 Banks、Bank Conflict 与加载期 Repack（一箭双雕）**  
   GPU 的 Shared Memory 按 4 字节步长循环条带化划分为 **32 个独立存储体（32 Banks）**，映射关系为 `bank_id = (byte_addr / 4) % 32`。当一个 Warp 的 32 个线程同拍访问 32 个不同 Bank 时，1 拍并发完成；若多个线程落入同一 Bank 的不同地址，则发生 **Bank Conflict**，被迫退化为多拍串行排队。  
   进一步地，NVIDIA Tensor Core 的 `mma.sync` 指令对“Warp 内 32 个线程各自应持有矩阵哪几个元素”有着特定的交错寄存器布局。若 4-bit 权重按普通行主序存放，读入 SMEM 再按此交错布局分发给线程，既易撞上 Bank Conflict，又需要额外寄存器洗牌指令倒腾数据。  
   利用推理期权重**只读不变**的特性，Marlin 在**模型加载期执行一次性 Repack（离线洗牌重排）**：直接按照 `mma.sync` 32 线程寄存器的精确交错槽位把 4-bit 权重和 FP8 scale 重新排布落盘。这一设计实现了一箭双雕——推理热路径上既达成**零 SMEM Bank Conflict**，又使每个线程解包后的数据**天然就位在 `mma.sync` 目标寄存器槽位**，无需片上挪动、直接开算。

2. **寄存器原地位运算解包与访存延迟隐藏（Latency Hiding）**  
   从 GDDR6X / HBM 搬运权重（约 `400–800 cycles`）远慢于在寄存器内执行位掩码、移位与快速位拼接把 4-bit `E2M1` 还原为 BF16 并乘上局部 `s_block`（寥寥数条极轻量 ALU 指令）。配合 `cp.async` 多级异步缓冲流水线，GPU 在等待下一批 4.5-bit 权重从 DRAM 运达片上的数百周期空档内，顺手把刚抵达的一批权重在寄存器内原地解包并喂给 `mma.sync`——解包计算时间几乎**完全隐藏在长延迟 DRAM 访存之后**，最终呈现纯带宽打满的理想性能形态。

---

## 四、工程混合精度协同实战：单卡部署 Qwen4-35B-A3B-FP8 四精度全链路拆解

在实际生产推理系统中，对整张计算图“一刀切”使用单一精度往往顾此失彼。更合理的工程范式，是按各模块的**参数占比、误差敏感度与 Roofline 瓶颈类型**协同配置混合精度。以单张 48 GB 扩容版 RTX 4090（SM89）部署 **Qwen4-35B-A3B-FP8 原生 MTP 投机解码**（约 35B 总参、每 token 激活约 3B）为例，同一推理链路中同时协同运行着 **4 套精细分工的精度策略**：

| 模块与链路职责 | 显存与形状特征 | 采用精度与执行引擎 | 核心工程依据与实测账本 |
| :--- | :--- | :--- | :--- |
| **① 809 个敏感小投影 + Target `lm_head`**<br/>（`mlp.gate` router、`in_proj_ba`、`out_proj`、`hc_up/down` 及主模型输出头） | 参数占比低但极瘦（如 `(64, 2048)`）；Target `lm_head` 占 `1,017.1 MB` | **保留原生 BF16**<br/>+ CuTe-DSL Skinny GEMM（vLLM PR #73269） | Router 量化偏移会直接选错专家，极瘦矩阵亦凑不满 `128×128` 块；Target `lm_head` 留 BF16 守住投机解码**数学无损验证**；大头投影有效带宽推至 `874–922 GB/s` |
| **② 256 专家路由 MoE 主体**<br/>（40 层，每 token 激活 top-8 路由专家） | 占 35B 总参数 90%+，是单卡装入与单步耗时的最大权重主体 | **W8A8 Block-wise FP8 `[128, 128]`**<br/>+ `silu_and_mul_per_block_quant` 融合核 | 离线块缩放压半体积并保高精度；`1×128` 动态量化与激活融合仅耗 `0.083 ms/step`，且高并发直享 `2×` 原生 FP8 算力 |
| **③ Draft `lm_head`（MTP 草稿头）**<br/>（每步串行自回归 $K$ 次，$M = 1$） | 原始 `[248,320, 2,048]` 达 `1,017.1 MB`，原生 3 次占整步解码 21.4% | **W4A16 NVFP4（`Marlin`）**<br/>+ `248K → 128K` 词表裁剪 + 图内 `index_select` | `M = 1` 极端访存受限；`G=16` 两级放缩余弦相似度 **`0.9955`**、接受率无损（`91.2% vs 90.7%`）；单算子微基准 `1.089 → 0.165 ms`，端到端 Trace 单次 `1.062 → 0.165 ms`、3 次合计 **`3.19 → 0.50 ms`**（-84.3%） |
| **④ 10 层全注意力 QSA KV Cache**<br/>（其余 30 层为固定状态线性注意力 GDN） | 加载 35B 权重已占 `36.5–38.2 GiB`，48 GB 卡仅余 `~7–9 GiB` 留给 KV | **FP8 KV Cache**<br/>（`--kv-cache-dtype fp8`） | 剩余 `7–9 GiB` 显存容量直接翻倍撑出 **`230K–304K` token 容量**（48K 长对话与并发评测全程 0 抢占）；历史 KV 搬运减半，全部 40 层注意力总耗时仅 **`~0.70 ms/step`**（4.7%） |

这套四精度协同配合投机步数从 `K = 3` 扩至 `K = 6` 后，在单并发多轮长对话（均长 `35.5K` / 峰 `49K`）上端到端解码吞吐由 `203.7 tok/s` 提升至 **`284.3 tok/s`（+39.6%）**，全量 1,319 题 GSM8K 准确率与基线严格持平。

---

## 五、核心机制辨析与常见工程误区

1. **既然部署的是 `Qwen4-35B-A3B-FP8` 权重，给 Draft `lm_head` 上在线 NVFP4 会不会触发“FP8→BF16→FP4”的二次绕路损精度？**  
   **完全不会绕路。** 官方 FP8 权重文件中仅 256 个路由 MoE 专家以 FP8 存储，而 `lm_head` 以及上述 809 个敏感小投影在硬盘中**出厂即为未量化的纯 BF16**（`1,017.12 MB`），送入 `lm_head` 的激活向量 `hidden_states` 亦为原生 BF16。启用在线 NVFP4 是在加载期直接执行一次 `BF16 → NVFP4 (G=16) + Marlin Repack`，推理期激活保持 BF16 零折腾；相反，强行对 Draft `lm_head` 用 FP8 PTPC，反而要在推理期多跑一次激活量化核并多搬 `1.8×` 的权重字节。

2. **在 FP8 家族内部，为什么 `E4M3` 取消 `Inf` 仅留 1 组 `NaN`，而 `E5M2` 保留完整 `Inf / NaN`？**  
   `E4M3` 仅有 4 位指数，若按标准 IEEE 754 将 `E = 1111` 全部划给 `Inf / NaN`，最大有限值只有 `240`；回收 `E = 1111` 的前 7 个尾数组合（仅留 `S 1111 111` 作为 `NaN`）后，最大值几乎翻倍至 **`448`**，极大拓宽前向权重与激活的动态范围。而 `E5M2` 拥有 5 位指数（上限已达 `57,344`），专司动态范围剧烈波动的反向传播梯度，保留标准 `Inf / NaN` 便于训练期及时捕捉梯度爆炸并触发动态 Loss Scaling 回退。

3. **同样是消除 Shared Memory Bank Conflict，Marlin 的加载期 Repack 与传统 Padding / Swizzle 有何区别？**  
   传统 Padding（每行多垫空白槽位）和 Swizzle（异或重排 SMEM 地址）针对的是动态写入的激活或通用矩阵块，在运行期消除 SMEM 读写的 Bank 冲突；而 Marlin Repack 充分利用**权重在推理期静态只读**的先验，在加载期直接把 4-bit 权重和 FP8 scale 按 `mma.sync` 32 线程寄存器的交错需求预先排布，不仅消除 SMEM Bank Conflict，更连带着消除了从 SMEM 到寄存器后的跨线程重排开销。

4. **Draft 词表裁剪至 128K 后需要把紧凑下标映射回 248K 真实词表 ID，为什么 `torch.index_select` 不写成 `@triton.jit` 也是纯 GPU 执行且不打断 CUDA Graph？**  
   在 PyTorch 中，Python 层只扮演 CPU 侧发号施令的“遥控器”。只要张量驻留在 `cuda` 设备上，调用 `torch.index_select(table, 0, draft_idx)` 会由 PyTorch C++ Dispatcher 直接分派至内置 CUDA C++ 核（如 `indexSelectSmallIndex`，单次耗时仅 **`1.47 µs`**），全程异步运行在 GPU 上；只有当热路径调用 `.item()`、`.tolist()`、`.cpu()` 或把 GPU 张量值拉回 Python `if` 分支时，才会触发 CPU-GPU 同步并打断 CUDA Graph。预分配静态地址的短词表映射数组配合图内 `torch.index_select`，即可在零同步前提下 100% 录进 CUDA Graph。

5. **SM89 上的“低并发 W4A16 + 高并发 W8A8 FP8”双轨格局在下一代硬件上会如何演进？**  
   这一双轨妥协源于 SM89（RTX 4090）与 SM90（H100）均缺失原生 4-bit Tensor Core 乘加指令。进入 **Blackwell（SM100 B200 / SM120 RTX 5090）** 时代后，第 5 代 Tensor Core 将 **NVFP4 / MXFP4 原生块缩放矩阵乘** 直接硬化进硅片，单并发极低字节搬运优势与高并发成倍算力吞吐首次在同一 4-bit 浮点格式上合流。

---

### 延伸阅读

- [NVIDIA GPU 架构演进、Tensor Core 矩阵乘指令与 FlashAttention 协同优化全景](/notes/inference/gpu-arch-gemm-flashattention)：深入梳理 SM80/SM89/SM90/SM100 四代微架构断代、Swizzle 与 `mma.sync → WGMMA → tcgen05.mma` 演进；
- [Qwen4 混合注意力架构与长上下文演进](/notes/inference/qwen4-arch-attention-evolution)：拆解 30 层线性注意力 GDN、10 层全注意力 QSA、HyperConnection 与 CPU Offload Engram 的架构与存储账本；
- [Qwen4-35B-A3B-FP8 原生 MTP 投机解码单卡推理优化（vLLM PR #73269）](/projects/qwen4-mtp-vllm-sm89)：查阅本文对应的 SM89 Skinny GEMM、Draft `lm_head` NVFP4 + 128K 词表裁剪与全量 GSM8K / 长对话端到端实验数据。
