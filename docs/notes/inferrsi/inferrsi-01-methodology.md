---
title: "InferRSI 01 · 通用推理优化方法论：天花板建模、证据分级与反面案例"
date: 2026-12-14
summary: "系统梳理 L1–L3 天花板建模、Model SOL、L0–L5 证据金字塔、7 步自顶向下归因、写 Kernel 6 铁律与典型反面案例库。"
tags:
  - "InferRSI"
  - "Roofline"
  - "SOL建模"
  - "Benchmark"
featured: false
order: 2
---
# InferRSI 01 · 通用推理优化方法论：天花板建模、证据分级与反面案例

> **来源说明**：本文为阅读与学习开源项目 [InferMatrixLab/InferRSI](https://github.com/InferMatrixLab/InferRSI) 及 [OpenRSI-AI-Infra-Bench](https://github.com/OpenRSI-Foundation/OpenRSI-AI-Infra-Bench) 过程中整理的结构化工程笔记，聚焦源码锚点与可验证避坑清单。

::: info
**定位与范围**：本篇系统提炼 InferRSI `playbooks/measurement/`（6 篇）、`playbooks/planning/`（3 篇）、`playbooks/optimization/kernel-writing-guide`（1 篇）以及 `casebooks/inference/`（主方法 + 4 份真实案例），外加 `OpenRSI-AI-Infra-Bench` 提炼的 5 大高频 Runtime 模式作为对照。
**核心价值**：这是整个 InferRSI 知识库中**最跨硬件、最跨框架、最保值**的内功——它把资深 AI Infra 工程师脑中的“先算上限 → 再定证据 → 顶层归因 → 控变量实验 → 记负结果”编码成了可执行的硬纪律。
:::


---

## 全链路决策流程总览

在改任何一行模型或引擎代码前，InferRSI 强制要求按以下 6 步闭环推进（对应具体 Playbook）：

1. **先算理论上限，判断值不值得干**：`performance-ceiling-analysis`（单算子/阶段 L1–L3）+ `model-sol-analysis`（全模型 Prefill/Decode Speed-of-Light）。
2. **冻结评测契约，防止指标失真**：`inference-benchmark-design`（Goodput 优先、多负载 Regime、统计与共享机纪律）。
3. **严守证据金字塔，禁拿低级证据吹高级结论**：`dense-performance-evidence`（L0 → L5 分级与升级规则）。
4. **自顶向下做因果归因**：`diagnose-inference-bottleneck`（7 步法：目标 → 热点 → 加 Scope → 加指标 → 三分归因 → 必要时进 Kernel → 对照实验证实）。
5. **在搜索空间内锁死实验轮次**：`optimization-search-policy`（7 阶段锁死 + 负结果转约束 + 停滞逃逸），并在需要写算子或调系统调度时分别查 `kernel-writing-guide`、`calibrate-serving-simulation`、`assess-serving-preemption`、`evaluate-elastic-serving-placement`。
6. **查阅反面案例库，避开别人踩过的坑**：`inference-optimization-casebook`（把失败当**条件证据**而非死黑名单）。

---

## 天花板与 Speed-of-Light 建模（动手前先算“物理极限”）

### 三层天花板模型（`performance-ceiling-analysis`）

| **层级** | **需要什么** | **产出什么** | **核心公式与判别标准** | **常见失效陷阱** |
|-|-|-|-|-|
| **L1 理论上限** | 模型 Config + 硬件峰值表 + **Checkpoint 双门禁** | 理论 Roofline 边界与算术强度（AI） | 线性层 `FLOPs = 2·B·S·in·out`；Attention `≈ 4·B·H·S²·d`；`AI = FLOPs / Bytes`；`ridge = peak_FLOPs / peak_BW`；`AI < ridge` → memory-bound | 仅用规格书标称峰值（可能低于/高于实跑频率）；漏算 KV/激活/通信；算法改变会重写工作量与旧天花板 |
| **L2 实测组件上限** | 目标卡实测（ERT + `nsys`/`ncu`） | 实测峰值与 Kernel `SOL%` 五分法 | **Memory SOL高/Compute低**→访存受限；**Compute高/Memory低**→计算受限；**双低+小kernel+高CPU**→Launch受限；**双低+集合通信长**→通信受限；**双低+同步多**→Sync受限 | 跨卡插值估算；无通用 SOL% 截止线可直接判定“已饱和” |
| **L3 端到端上限** | 各阶段墙钟拆解（Profiling） | Amdahl 端到端提速上限 | `S_total = 1 / Σ(f_i / s_i)`；单阶段可回收占比 `H_i = f_i · (1 - 1/s_i)` | **把并发重叠的 kernel 时长直接相加当 E2E 拆解**（必须用非重叠暴露时间） |

- **Checkpoint 权重对账双门禁（源自 HuggingArch）**：只要 L1 估算涉及权重字节，必须先过两道门，未判定即视作失败（`INSUFFICIENT_EVIDENCE`）：

  - **Gate 1（双向 Per-Tensor Join）**：safetensors 头里每个 tensor 必须被分析名选中，每个非 buffer 分析名也必须匹配到头 tensor，**总字节数碰巧相等不能掩盖残差或错配**。
  - **Gate 2（Per-Rank 权重账本）**：逐存储轴声明切分策略（replicated / split）；整除不了时按声明规则 refuse/co-own/pad，**严禁悄悄换一个能整除的并行度**。
- **两道阈值法则（Two-Threshold Rule）**：只有当一条实测记录**违背了它自己记录的峰值**（自相矛盾）时才可拒收；若只是跑得比独立算出的 L1 理论下界更快，只能**标红复核**（查权重计数与实跑频率），不能直接作废。

### 全模型 Prefill/Decode Speed-of-Light（`model-sol-analysis`）

将单算子 Roofline 推广到整模与多卡并行布局（`HuggingArch@e69d20a0`），最关键的 5 条工程铁律：

1. **先锚定再定价（4 门全过）**：Weights（Gate 1+2）→ Shapes 维度闭合 → KV 类型（per-token vs recurrent）→ **KV 增长定律**（`global` / `window` 封顶 / `compressed` / `constant`，不能把滑窗层按 global 算）。
2. **因果注意力对数公式**：Prefill 不能按 $s^2$ 算，须用因果对数 $s_{\text{pairs} } = s_q (s_{kv} - s_q) + \frac{s_q(s_q+1)}{2}$；Decode 须按真实服务形态（如 Absorbed MLA）定价。
3. **定价“框架实际跑的融合后图”**：未融合图会高估 launch 与激活往返，而框架并未执行的“脑补融合”会低估字节数——每条融合须有 `path:line` 源码锚点；权重带宽按**存储格式**（含 packing/scale），算力按 **MMA 发射宽度**，两者不同。
4. **显式通信与 MoE 偏斜**：

   - Sharding 变化处显式插集合通信（partial→full 用 AllReduce；sharded→replicated 用 AllGather；MoE 用 AllToAll），按算法计字节与跳数（Ring `(N-1)/N·T`、One-shot `(N-1)·T`、Two-shot `2(N-1)/N·T`、NVLink SHARP `2` 跳 `(N-1)/N·T`）。
   - **MoE 路由偏斜**：最忙 rank 的路由行数倍率为 $\frac{\rho + (k-1)(E-\rho)/(E-1)}{k}$；**没有实测偏斜因子** $\rho$ **时必须报 unknown，严禁默认** $\rho=1$。
5. **严禁混淆“资源总下界（Bound）”与“串行逐算子估计（Serial Estimate）”**：

   - **Conditional Bound**（跨资源取 $\max$ 的总不可消除需求 / 峰值）：不含未测的 launch floor 和链路延迟，**只有它能用来驳回不合理结果**。
   - **Serial Estimate**（$\sum_{\text{op} } \max(t_{\text{comp} }, t_{\text{mem} }, t_{\text{comm} }, t_{\text{launch} })$）：假设算子间零重叠，真实引擎靠多流重叠可以跑得比它更快，因此**只能标旗，绝不可叫“Bound”**。
   - **容量先行**：单卡放不下权重 + 1 个请求的 KV，就不许输出任何耗时预测。

---

## 性能证据分级与 Benchmark 设计纪律

### L0 → L5 证据金字塔（`dense-performance-evidence`）

| **等级** | **证据类型** | **能证明什么** | **绝不能证明什么** | **合格门槛与升级规则** |
|-|-|-|-|-|
| **L0** | 正确性检查 | 不破坏声明的输出契约 | 任何性能收益；**`md5` 一致 ≠ 语义正确**（可能匹配到错误基线） | **永远最先收集**，核查真实内容而非仅哈希 |
| **L1** | 单算子 Microbench | 隔离算子本身变快 | **端到端推理吞吐**（不在关键路径上则 E2E 收益为 0） | 固定 shape/dtype、剔除 warmup、同步计时、≥10 次重复报 median±IQR；**仅在 L2 确认该算子在关键路径后才做** |
| **L2** | 组件 Profiler（`nsys`/`ncu`） | 瓶颈在哪个阶段/算子、算力还是访存受限 | 真实多并发排队下的服务吞吐 | 跨卡/跨会话可靠指标：**call count、时间占比、SOL%**；**绝对 ms 波动 ±10%\~2× 不可跨卡直比** |
| **L3** | 固定场景 E2E | 特定负载/并发下的端到端提速 | 生产混合并发/突发流量表现（C=1 提速在 C=8 可能反转） | 同硬件/软件/模型/输入、≥3 次重复、**AB/BA 交替防漂移** |
| **L4** | 多负载 Serving Goodput | 在吞吐、延迟、Replay 多场景不违约且无回归 | 真实线上二阶效应与长稳 | 仅 L3 胜出值得全场景验证时升级 |
| **L5** | 线上生产 A/B | 真实业务 KPI 收益 | — | 需分流基础设施与统计功效 |

### Benchmark 设计铁律（`inference-benchmark-design`）

1. **Goodput 优于 Raw Throughput**：$\text{goodput} = \frac{\text{SLO 内完成的请求数} }{\text{时间} }$；靠牺牲延迟超标换来的裸吞吐不算赢。
2. **三类必选 Regime 分开汇报**：**Throughput**（饱和负载测最大可持续 Goodput）、**Latency**（低负载测响应度）、**Replay**（BurstGPT / Azure / ShareGPT / Mooncake 等贴合业务的真实 trace 突发）。优化常在一个 Regime 涨、另一个跌，**绝不可未披露权重就合并成单一总分**。
3. **聚合顺序与统计审慎**：先算每个 trial 的请求均值再跨 trial 取中位数（median of trial means），与把所有请求池化取中位数（pooled median）是不同统计量；超时/失败请求必须留在分母中；高方差标 `INCONCLUSIVE`，绝不硬凑 PASS。
4. **共享机测量纪律（同窗口原则）**：同“型号类别”≠ 同设备；共享集群上跨时间窗对比无效，必须同窗口交替运行、独享设备、记录邻近负载。
5. **终态独立复验与 Evidence 目录**：没有冻结 `RunSpec` 或中途改过验证脚本的实验一律 `INCONCLUSIVE`；提交前必须重启并按规范启动器复验最终代码，**Best-seen 探测结果与 Delivered 交付结果分开汇报**。

---

## 自顶向下瓶颈归因（`diagnose-inference-bottleneck` 7 步法）

不要一上来就开最细粒度的 Kernel Profiler，严格按 7 步逐层下钻：

1. **定目标（Choose objective）**：先锁死指标（吞吐 / TTFT / TPOT）、单位与起止时钟；**把 Prefill 与 Decode 分开剖面**，混测会掩盖两者各自瓶颈。
2. **找热点（Find hotspot）**：粗剖定位主导阶段（尾延迟看目标分位请求；批处理追决定结束时间的最后一个完成请求；稳态吞吐追背压链条）。
3. **加 Scope（Add scope）**：给热点套嵌套命名区间并按条件切片（如只看 decode 步），用统一时钟关联请求、chunk 与设备事件。
4. **挂重指标（Add metrics）**：只在关键 Scope 挂高开销指标（shape、CPU/GPU 时间、搬运字节），问清“哪个输入/队列槽/提交/完成最后到达卡住了下一步”。
5. **三分归因（Attribute）**：

   - CPU 忙 + GPU 空隙 → **Host 提交/准备迟到**；
   - GPU 忙但 Kernel 间有等待间隙 → **通信 / 同步 / 跨流依赖**；
   - Kernel 自身占满时间 → **设备执行受限（仅此时才进第 6 步）**。
   - **合并重叠区间**计算真实暴露时长，并用 Amdahl 检查剩余上限是否覆盖目标缺口。
6. **下钻 Kernel（Go into kernel）**：仅对设备受限的 Scope 查访存流量、任务切分或 occupancy，提出可证伪假设。
7. **对照证实（Confirm）**：预测“局部信号变化 + 端到端指标变化”，同时写出竞争性解释，用单因素对照证实。**局部信号改好了但 E2E 没动 → 归因未成立，立刻回到第 2 步重找新瓶颈！**

---

## 实验搜索治理、算子决策与系统规划

### 七阶段锁死实验循环与停滞逃逸（`optimization-search-policy`）

解决优化 Agent（及人类工程师）四大通病——熟路径偏见、过早跑昂贵 E2E、不记失败教训、不查先例盲干：

```text
Phase 1 读上下文（Profile + 配置 + 先例案例库 + 负结果记录 + Amdahl 占比）
  ↓
Phase 2 显式立假设（“改 X → 指标 Y 提升，因为 Z”，标明支撑证据）
  ↓
Phase 3 单因素改动（严禁同一轮同时改评测协议、测量环境或基线）
  ↓
Phase 4 先验正确性（破坏正确性立刻丢弃，绝不花算力测坏候选）
  ↓
Phase 5 按成本阶梯评测（静态分析 → 单算子 → 组件 Profile → C=1 → 多 Regime → 生产回放）
  ↓
Phase 6 裁决并强制记录（better / worse / inconclusive，负结果也必须入库转为搜索约束）
  ↓
Phase 7 保留或回滚（不达预期坚决回滚，保住可重启的 Incumbent）
```

- **4 条停止与升级抽象层级信号**：

  1. 当前机制可移除时间已小于目标缺口或本地测量噪声；
  2. 所有剩余阶段的 Amdahl 上限之和仍低于目标（局部调优无解，必须改架构或目标）；
  3. 同一假设连续 **3 次** 因方差返回 inconclusive（先修测量协议或换方向）；
  4. 负结果饱和 → **停滞逃逸**：从 `tiling/batch_size` 等局部参数升级到更高抽象层（`fusion / work elimination / ownership / residency / overlap / PD disaggregation`），必要时打包现状开新上下文打破思路锚定。

### 写自定义 Kernel 的决策树与 6 条跨框架血泪铁律（`kernel-writing-guide`）

- **何时写**：Profiler 确认在关键路径且逼近上限；≥2 个相邻算子可融合以**减少 DRAM 读写流量**（不是为了省 Python 调用开销）；或需要官方库未覆盖的 dtype/量化变体。
- **何时千万别写**：单个 elementwise 算子、独立 GEMM（cuBLAS 已极强）、标准 Attention（用 FlashAttention）、Host/GIL 调度瓶颈。
- **框架路由（CUDA Ampere+）**：融合 elementwise / 归约（Softmax/LayerNorm/RMSNorm）/ 自动调优 GEMM → **Triton**（Hopper 起始 `BLOCK_SIZE=1024`，Ampere `512`，GEMM tile 起始 `128/256/64` vs `64/128/32`）；显式 SMEM/Tensor Core MMA 或定制 FlashAttention → **CuTe DSL (CUTLASS 4.x)**；定制集合通信 → NCCL/CUDA。
- **6 条必须先于 Benchmark 核查的通用正确性铁律（违反易静默算错或掉速）**：

  1. **超越函数（`exp/log/erf/tanh`）必须 `fp16/bf16 → fp32 → cast back`**；
  2. **热路径 wrapper 严禁 `.item()`**（强迫 CPU-GPU 同步约 50–100 µs/次，可用 `data_ptr()` 替代构造 seed）；
  3. **C/Triton 整除向零截断**：负数偏移下 `-7 // 2 = -3, -7 % 2 = -1`（不同于 Python 的 `-4, 1`），应保证索引非负或写 `(idx % BLOCK + BLOCK) % BLOCK`；
  4. **预分配输出张量**，避免热循环内重复创建 Python/Tensor 对象；
  5. **Triton `tl.dot` 不会自动提升累加精度**，必须显式声明 `tl.zeros(..., dtype=tl.float32)`；
  6. **非整除 shape 强制 mask load/store**，且 serving 启动前须预热/缓存 `@triton.autotune` 编译产物。
- **验收顺序**：写 `kernel_fn + reference_fn + get_inputs()` → 跨 shape/dtype/tail 验数值等价 → 再用 `ncu` 确认目标指标真实下降。

### 仿真筛选、服务抢占与弹性部署规划（3 篇进阶 Planning Playbook）

1. **仿真器校准筛选（`calibrate-serving-simulation`，Vidur v2 & AMD Infera）**：

   - 严禁把学出来的仿真器预测叫“物理上限”；必须在算子签名中拆分 Prefill/Decode，并在**接近容量边界处**挑战它（Vidur 附录在近满载场景最大误差达 **12.65%**，绝不存在“普适 <9% 误差”）。如果仅用求和 KV 体积预测，须用“总 KV 相同但上下文长度分布不同”的 batch 压力测试；当不确定性超过候选排序差距时，保留非支配集合而非强选单一赢家。
2. **服务抢占评估（`assess-serving-preemption`，Orca & FastServe）**：

   - 先辨明到底卡在哪（等整批结束 / KV 满无法准入 / 长 prefill 干扰 / 长请求占槽饿死短请求 / 状态恢复等待）。
   - **6 大红线**：普通迭代边界不能半路打断 Prefill；不能把未知输出长度当成从 prompt 可知；**必须统计所有已开始未完成请求（含挂起请求）的 KV** 而非仅运行中批次；不能仅因部分预留空间未用就删预留策略；**基于重算的驱逐必须有 forward-progress 不变量**防两任务互相踢出死循环；H2D/D2H 与同机 IPC 归本地资源，只有跨节点才算 Network。
3. **弹性部署与迁移评估（`evaluate-elastic-serving-placement`，Llumnix & LoongServe）**：

   - 严格区分**跨副本迁移（Llumnix，换归属实例不换切分）**、**弹性序列并行（LoongServe，改长上下文并行组）**与 **PD 分离/前缀复用**。
   - **核心避坑**：集群总空闲显存充足 ≠ 单个受阻请求能放下（内部碎片 vs 跨实例碎片）；**不能把 Llumnix 20–30 ms 的末轮停机时间当成总迁移时间**，须验证 pre-copy 能否追上新生成 KV；虚拟 headroom 只是记账技巧，不是额外显存也不保证租户公平；ESP 即使不迁移已有 KV，也要计入**持续发生的分布式 Attention 通信开销**。

---

## 真实反面案例库（`casebooks/inference/`）与 `OpenRSI` 5 大实战模式

### `InferRSI` 4 个代表性案例：把失败沉淀为“条件约束”

案例库检索铁律：**先全文 `grep` 原始自然词保证高召回，再用结构化字段排序**；每条失败记录不是永久黑名单，而是标明“**什么条件变了、先做哪个最低成本验证才值得重开**”：

1. **有限批次的占用率幻觉（`admission-drain-occupancy`，Drama3 B300 C64）**：

   - 256 请求中，客户端持续准入阶段纯 decode 平均批大小高达 **60.7 / 64**，但末尾 drain 阶段只有 **8.8**，拉低全 trace 均值至 **28.1**。
   - **教训**：拿全 trace 平均 batch 当稳态占用会误判调度余量；反过来拿截取的高峰段占用率去吹端到端提速同样是作弊——验收必须保留完整请求集合（含末尾 drain）。
2. **Qwen-Image B300 拒绝方向账本（`qwen-b300-rejected-directions`）**：

   - **H3（Q/K RMSNorm + 复数 RoPE 融合）**：单算子测试通过，但整图质量崩溃被回滚（属于**质量拒绝**；后续 H10/H13 换实现后得以保留，证明**单次实现失败不代表否定整类方向**）。
   - **H6/H7（局部算子硬套 Graph）**：引入额外 replay/copy 开销，无端到端收益被移除。
   - **H17（宿主机噪声污染）**：并发诊断导致抖动，不能误判为代码回归；**H18（仅入队诊断快、未做 E2E 集成）**：归类为未集成线索而非收益。
3. **Drama3 B300 隐蔽故障（`drama3-rejected-directions`）**：

   - **共享 cuBLAS Workspace 干扰**：异步重叠在早先固定请求测试通过，但真实服务 WER 崩坏——最终定位是共享 ATen cuBLAS workspace 竞争，改独立专用 capture 后恢复。
   - **A/A 校准防错怪模型**：初始前缀复用对齐失败其实源于 private padding 历史未清零，做完全物理行重置 + A/A 测试才排除假阳性。
   - **VMM 透明权重压缩**：正确性与生命周期全过，但固定计时门禁未达标——映射标志与逻辑容量不等于真实带宽收益。
4. **多模态 EPD 静态配比与顺序消除（`epd-cold-provisioning`，4×H800）**：

   - 代理模型 $C(e) = \min(e \cdot \mu_E, (N-e)\cdot \mu_{PD})$ 在 $\mu_E=25.10, \mu_{PD}=13.71$ 下推荐 `2E:2PD`；但初测顺序 `[1,2,3]` / `[3,2,1]` 把 `2E:2PD` 永远夹在中间形成位置混杂！后续补做拉丁方轮换 `[1,2,3] / [2,3,1] / [3,1,2]` 才确认 `2E:2PD` 在吞吐（+10.7%\~13.8%）和 P90 TTFT 领先，同时观察到 P90 TPOT 略升（18.5–18.8 ms vs 17.6–18.0 ms）的典型权衡。

### 对照 `OpenRSI-AI-Infra-Bench` 14 个上游 PR 印证的 5 大高频 Runtime 瓶颈

在真实生产多模态 Serving（单卡 H100、权重与采样锁死）中，最高频、ROI 最大的优化往往发生在**模型本体周围的 Runtime**：

1. **空转线程抢物理 CPU 核**（busy-spin wait 改 sleep，单 PR 流式吞吐 **+32.5%**）；
2. **跨 Stage 反复 Tensor ↔ Python List 序列化**（改原生 Tensor 透传，延迟打包到最终响应）；
3. **冗余与被丢弃的计算**（未用 quantizer 重建、逐通道重分配、越界特征提取）；
4. **细碎小 GPU Kernel 启动碎片**（补齐 Prefill / Decode / Vocoder CUDA Graph、融合 embedding、切 FA4）；
5. **Prefill 与 Decode 未流水线重叠**（改为异步 Prefill，让请求 $k+1$ 的 prefill 与请求 $k$ 的 decode 重叠）。
