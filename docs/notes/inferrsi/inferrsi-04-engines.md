---
title: "InferRSI 04 · 主流 LLM 推理引擎核心机制（vLLM V1 / SGLang / LMCache / DeepInfer）"
date: 2026-12-14
summary: "源码级对比 vLLM V1 调度预算与异步 KV 释放、SGLang RadixCache/HiCache/KL 门禁、LMCache 分层内存与 DeepInfer 前沿机制。"
tags:
  - "InferRSI"
  - "vLLM"
  - "SGLang"
  - "LMCache"
  - "推理引擎"
featured: false
order: 5
---
# InferRSI 04 · 主流 LLM 推理引擎核心机制（vLLM V1 / SGLang / LMCache / DeepInfer）

> **来源说明**：本文为阅读与学习开源项目 [InferMatrixLab/InferRSI](https://github.com/InferMatrixLab/InferRSI) 及 [OpenRSI-AI-Infra-Bench](https://github.com/OpenRSI-Foundation/OpenRSI-AI-Infra-Bench) 过程中整理的结构化工程笔记，聚焦源码锚点与可验证避坑清单。

::: info
**定位与范围**：本篇系统提炼 InferRSI `systems/engines/`（vLLM V1、SGLang、LMCache、DeepInfer）与 `records/`（TensorRT-LLM、LMDeploy、Transformers 等）共计 25 份源码级 Skill 与 Record。
**证据边界提醒**：全部条目在原库中均标注为 `candidate / not_run` 或 `locally_verified: false`，属精确锚定上游源码 Commit 与行号的状态契约与调优指南，跨版本或跨硬件落地须在本机重验。
:::


---

## 全引擎机制与核心风险一览

| **引擎 / 组件** | **核心机制主线** | **最易踩的“反直觉”深坑** | **源码快照锚点** |
|-|-|-|-|
| **vLLM V1** | 多维解耦调度预算、Block Pool 引用计数、Async KV Connector 双释放屏障 | 队列长 ≠ KV 耗尽；异步预留 token ≠ KV 可用；响应 finish ≠ block 可复用 | `vllm@2521446a` & `7f730b4c` |
| **SGLang** | `RadixCache`/`UnifiedRadixCache`、HiCache L1/L2/L3、Replica vs Attention DP、PD 分离、KL 一致性门禁 | 原始 `ServerArgs` 不是生效配置源；L2 Host 缓存无法跨实例共享；deferred PD 下 readiness 不足以写 KV | `sglang@16176278` & `f7ad4345` |
| **LMCache (MP)** | 独立进程池、L0/L1/L2 三层 KV、Store/Prefetch 保留对偶、Lazy Offload、Multi-L1 | LRU/ARC ratio 源码按 **key 数**而非字节算；`IsolatedLRU` 未注册 salt 会被清空；`fs` 适配器无驱逐 | `LMCache@c3b875a` |
| **DeepInfer** | 零开销延迟调度（ZOS）、YoCo 有界窗口截断重放、动态投机验证预算（MTP Varlen） | ZOS 造成 3 个输入状态滞后一步须设备侧修复；后续草稿置信度绝不可反选前序验证位 | `DeepInfer@8b161497` |
| **TRT-LLM / LMDeploy / HF** | PD 分离、TurboQuant KV 量化、Transformers KV Cache 契约 | 短 prompt/弱互联下 PD 分离更慢；LMDeploy TurboQuant 省显存但 H200 吞吐反而掉速；HF flag 不管 vLLM | `TRT-LLM@c9b18eef`, `lmdeploy@822dddb8`, `transformers@2126f65b` |

---

## vLLM V1：调度准入压力与异步 KV 生命周期审计

### 调度器（`Scheduler`）的多维解耦预算

端到端链路：`frontend request → engine core → scheduler output → executor/runner → attention/model/sampler → scheduler update`。

1. **四个彼此独立的配额上限（切勿混淆）**：

   - 运行槽位：`max_num_seqs`；
   - 准入槽位：`max_num_active_seqs`（或其 fallback）；
   - **scheduled-token 预算** 与 **runner input 容量预算** 相互独立；
   - 投机解码的 **draft slots 从可用 input 容量中扣除**。
2. **RUNNING 优先级与非分配类阻断**：优先考察 RUNNING 请求（但处于 RUNNING 的请求本步也可能被跳过）。在触达 KV 分配前，token 可用性、上下文边界、cadence、encoder 稀缺、grammar/streaming 门控、模型对齐都可能阻断推进。
3. **长 Prefill 限流前提**：`long_prefill_token_threshold` 在单请求（singleton）场景下会被自动禁用，且 adaptive 选项会抬高上限——必须先确认存在 `>1` 个合格请求才能归因于它。
4. **分配失败（`allocate_slots` 返回 `None`）时的排查顺序**：

   - 源码在返回 `None` 时可能**不触发抢占而直接停止分配**；
   - 必须先查 `has_pending_block_frees` 和 `_request_blocks_can_be_freed`（是否有延迟释放中的块），再去查抢占 victim 及 priority victim 被恢复的 token/input/encoder 记账。
5. **Waiting 准入前置**：本步已发生抢占、pause 状态、KV-holding 队列优先级、active-request 上限、blocked 状态、LoRA 上限均优先于新请求准入。

### 异步 KV Connector 的生命周期与释放契约

- **Block Pool 回收**：仅在引用计数归零后回到 free queue。
- **Async Load 链路**：`lookup → allocation → metadata → worker execution → completion → scheduler update`：

  - `lookup` 返回 `None` 代表未决，0 匹配不可走异步；`num_external_tokens == 0` 时即使 block 列表非空也不得授权 load。
  - 异步准入预留 block 但本步调度 **0 个新 token**，须等 `finished_recving` 才晋升 RUNNING；**其 computed-token 计数仅是预留记账，绝不代表 KV 已可用**。
- **Worker 与 Empty Step 铁律**：即使在 **empty step** 且 metadata 仍绑定时，也必须调用 `wait_for_save`；异步 save 必须保活源 block 直到 scheduler 看到 save 完成。
- **请求 Finish 后的“双保留屏障”**：

  1. Connector 的 delayed-free 所有权（直到报告 send/save 完成）；
  2. Scheduler 的 **in-flight-write fence**（独立条件）。

  - **致命陷阱**：把“响应 finish”等同于“block 可复用”，或把“send 完成”等同于“scheduler 写屏障完成”，都会导致静默过早复用脏块！
- **接收失败防卡死**：失败的异步接收**仍必须送达 `finished_recving`**，否则请求永久挂死；在 `7f730b4c` 快照中，多 KV group 布局拒绝扁平 `invalid_block_ids`，须改查请求级 `failed_recving`。

### 投机解码、并行、压测与扩展门禁

- **并行与注意力**：TP/PCP/DCP 组合与 world size / external launch / elastic EP 校验强耦合；`selector.py` 校验 KV dtype 并支持按 attention kind 覆盖。
- **投机解码验证**：`SpeculativeConfig` 区分 `standard / synthetic / block`（synthetic 接受率仅作性能实验，不证正确性）；`RejectionSampler` 严格区分 `accepted / recovered / target-only bonus` 语义，验收必须测 target 分布而不只测 greedy。
- **压测铁律**：必须扫描 **offered load**（无限速率突发无法建立可持续容量），并将失败请求与准入拒绝保留在分母中；不可用 dataclass 测试默认值替代真实 serving 配置；`Scheduler.make_stats` 受 `log_stats` 门控且不暴露全部分支原因。

---

## SGLang：RadixCache/HiCache、并行拓扑、PD 分离与 KL 门禁

### 四类状态解耦与前缀缓存契约

请求主链路：`HTTP/Engine → TokenizerManager → Scheduler/ScheduleBatch → TpModelWorker/ForwardBatch → ModelRunner/backend → results → DetokenizerManager`。

1. **状态解耦**：必须将**逻辑请求状态、物理 KV 槽位、前缀缓存节点、待决传输状态**分开追踪。一旦 locks 或 pool counters 出现发散，**立即停止一切性能优化**，先最小化复现生命周期缺陷；“OOM 变少”不证明请求状态正确或吞吐提升。
2. **`RadixCache` vs `UnifiedRadixCache`**：两者契约不同，**严禁将 full-attention 假设套用到 SWA 或 Mamba 混合状态**；改动内存行为必须覆盖 hit/miss 等价、部分前缀边界、压力驱逐、finish/abort 清理与 chunk 边界。
3. **HiCache（L1/L2/L3）的 4 条核心边界**：

   - **私有域限制**：L1（GPU）和 L2（Host RAM）均**私有于单个推理实例**，扩大 L2 绝不会产生跨节点共享；只有正确配置的 L3 存储后端才能跨实例共享。
   - **多 rank 预取共识**：多 rank 对命中数和取回前缀长度做 **minimum reduction** 保证一致，不能只用单 rank 本地命中数预测延迟。
   - **Direct I/O 回退**：开 direct I/O 时 `page_first` 自动回退为 `layer_first`（`page_first_direct` 为独立选项）。
   - **经济性准入**：**只有当传输成本低于重计算成本时才开前缀复用**，低复用或慢存储场景开 HiCache 反而拉高延迟。

### 运行时配置真相、并行拓扑与 PD 分离

- **配置真相源**：生效配置位于 **resolved namespace bags** 中，**原始 `ServerArgs` 不是运行时决策源**；不要绕过源码启动校验器。
- **两类 DP 绝勿混淆**：区分 **Replica DP**（模型多副本）与 **Attention DP**（TP 内部注意力分组），严格核查整除性与后端门控。
- **PD 分离全链路**：需双端追踪 routing、bootstrap 身份/room、early vs deferred slot reservation、readiness、目标索引分配、KV 传输完成、room cleanup、重试与取消。**关键坑**：在 deferred 放置路径（如 Mooncake 依赖路径）中，**仅有 readiness 不足以启动 KV 写入**。

### 调优门禁亮点：KL 一致性测试

SGLang 的验证体系特别强调把 **KL 一致性测试（`kl-consistency-test`）** 放在性能排序之前——专门检查 prefill vs decode 状态一致、batch 不变性与算子覆盖，因为它能抓住常规任务准确率（accuracy benchmark）容易漏掉的隐蔽 cache/state 损坏。

---

## LMCache（Multiprocess 模式）：分层 KV 与内存释放杠杆

### 三层数据流与 MP 并发模型

- **三层架构**：

  - `L0`：引擎自有 GPU KV；
  - `L1（Fast）`：默认 CPU pinned DRAM；可选 DAX slab 或 GDS NVMe slab（**启用 GDS L1 会禁用 DRAM 层**）；
  - `L2（Persistent）`：按序级联的可插拔适配器——`nixl_store`（主生产，不持久化）、`nixl_store_dynamic`（字节门控，2 级哈希树，换布局留孤儿文件）、`fs`（一 key 一文件，**完全无驱逐无界增长**）、`raw_block`（Rust，`io_uring`/NVMe passthrough 需 `/dev/ng*` 及 `RLIMIT_MEMLOCK ≥ 20 GiB`）、`dax` 及远端 `s3/redis/mooncake/3fs`。
- **数据流与 MP 并发**：`L0 → L1`（两阶段 reserve/finish）`→ L2`（异步复制，best-effort **失败不重试且 key 滞留 L1**，无同步 write-through）；lookup miss 时 `L2 → L1 staging → L0`。独立 cache-server 进程跨 pod 共享 L1，采用**客户端亲和 GPU 线程池**消除锁争用，每对象配读写 TTL 锁（**写 600 s / 读 300 s**）防崩溃死锁。

### 策略对偶、源码偏差与 RAM 释放排序

- **Store & Prefetch 保留对偶**：

  - Store：`default`（L2 写入后保留 L1）vs `skip_l1`（写完即删 L1，配 `--eviction-policy noop` 当纯写缓冲）；
  - Prefetch：`default`（L1→GPU 用完即删）vs `retain`（常驻 L1，利好共享 system prompt 但加剧 L1 驱逐）；
  - 唯一准入旋钮 `--l2-prefetch-max-in-flight`（默认 8）是**按数量（count-based）而非按字节**，调太高或滥用 eager/warm prefetch（warm 无前缀截断）易触发 `l1_oom` 风暴。
- **两个高危源码陷阱**：

  1. **驱逐 ratio 源码偏差**：文档写按内存比例驱逐（watermark 默认 0.8，ratio 默认 0.2），但 `LRU`/`ARC` 实际按 **key 数量比例**（`len(order) × ratio`）算，仅在 chunk 等长时与字节比例一致。
  2. **`IsolatedLRU` 白名单清空**：按 `cache_salt` 分配配额，**未注册的 salt 限额为 0 并在下个周期被全部清空**。
  3. **MP vs 单进程旋钮不可混用**：`lmcache.ttl` / `skip_save` / `save_decode_cache` / `max_local_cpu_size` 在单进程与 MP 下语义完全不同。
- **RAM 释放杠杆排序（由高到低）**：

  1. `skip_l1` + `noop`（最低常驻）；
  2. Prefetch 改 `default` 临时保留；
  3. 调低 watermark / 调高 ratio；
  4. Multi-L1 溢出到 DAX/GDS（仅 `OUT_OF_MEMORY` 时溢出，按 batch 原子分配，无跨 L1 去重/迁移）；
  5. Per-adapter serde（如 `fp8`，GDS L1 下不支持）；
  6. 懒分配 L1（默认初始 20 GiB 按需涨）。
- **验证口径**：按 **token 级**连续前缀拆报 L1/L2 命中率；盯紧 `l1_alloc_failure{during=l2_prefetch}` 和 `l2_prefetch_failure{reason=l1_oom}`；Multi-L1 跨 tag **只能加总 bytes，不可相加 ratios**。

---

## DeepInfer：三大前沿调度与解码加速机制


::: info
源自 `deepseek-ai/DeepInfer@8b161497`（参考实现仅断言支持 SM100 与 Ascend 950，属离线单模型引擎源码抽取，向连续批处理在线服务迁移需独立验证）。
:::


### 零开销延迟调度（Zero-Overhead Deferred Scheduling, ZOS）

- **核心思路**：把 decode 步序重排为 **`forward N → post-process N-1 → sample N`**，让上一步的纯 CPU 后处理与当前步 GPU forward 完全重叠（仅 decode 延迟，prompt 与非 ZOS 步立即执行；入口必须有 drain/flush 排空末步与取消状态）。
- **最核心的工程代价（陈旧状态枚举与设备侧修复）**：重叠会导致本步送入的 **3 个量滞后一步**：`query lengths`、`key lengths`、`input IDs`。Worker 必须做请求 remap：用置信度修可变 query 长度、按接受 draft 数修投机 key 长度、在设备侧 gather 延续 token 输入——代价是至少多占 1 步的 metadata、状态槽和 KV blocks。
- **同步守卫陷阱**：`forbid_cuda_sync` 可抓 PyTorch 可见同步，但 **CUDA event 等待可能逃逸检测**；此外源码尚不能完全证明在途 KV/状态复用的抢占竞态安全，迁移连续批处理时须重点审计。

### 有界滑动窗口重放（YoCo Prefill 截断）

- **适用门槛**：存在显式 Producer/Consumer 边界（边界前跑全前缀写入全长持久状态，边界后 consumer 仅跑有界尾部 query）。**真正的安全门槛是传递依赖闭包**，绝不能凭单层窗口尺寸推断整栈安全。
- **保留长度与可见区间公式**：

  - `keep = window + max_rollback`，其中 `max_rollback = max(value, DEEPINFER_USE_NEXTN_DECODE + 1)`；
  - 绝对位置 `p` 的可见 key 区间：`[max(p - window + 1, data_len - keep_tokens, valid_start), p]`，钳位至 `[0, pos + 1]`。
- **关键区别**：**Query 行压缩 ≠ 丢弃历史 Key**！边界仍须保存完整归一化 hidden 并由独立 pass 写入全长 KV；双模式 `mask`（保全部 query 行仅缩可见性，**计算中性，专作等价诊断参考，绝不可当性能收益汇报**）vs `compact`（裁前导行，全裁剪 chunk 钳位 `q_len - 1` 强制保留 1 行采样位）。
- **硬拒绝点**：开启截断（含 `mask`）会强行关闭 `prompt_logprobs`；**不支持跨抢占 bit-identical 重放**（等价对比中只要 preemption count > 0 就无效）。

### 动态投机验证预算（MTP Varlen）

- **核心建模**：DFlash 路径中 draft 仍按固定 `max_MTP_value` 完整采样，调度器**只动态削减 verify 行数（不省 draft 计算）**。

  - Warmup 在真实 graph 尺寸上拟合代价：`time(rows) ≈ baseline(rows) + max(0, slope) × rows + sampler(requests)`；
  - 全局优化目标不是“保接受长度不变”，而是最大化 **`expected_accepted_tokens / time(rows)`**（接受长度小幅下降但验证大幅变快仍可提吞吐）；用双优先队列按连乘累积接受率降序分配总行数与单请求前缀长度（`[1, draft_width + 1]`）。
- **最致命的统计学正确性铁律（逐位置独立性）**：在给定历史预算与其余分配时，**位置 `i+1 … n` 的置信度绝不可反过来决定位置 `i` 是否验证**，否则会依赖已采样早序草稿引入分布偏移！流水线下用两轮延迟协议：第 `N` 步 CPU 用 `N-2` 轮率定总行数，重叠 ZOS 下 Worker 在固定总行预算内用上步 GPU 置信度重分配每请求长度。
- **常见坑**：混淆置信头校准温度（`DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE`）与请求采样温度；误以为贪婪/低温就不走验证（实际由是否传入 `last_nextn_token_logprobs` 门控）；低接受率时仍按最大宽度预留 KV blocks 到下轮才裁剪，且宽 top-k 验证池按 `rows × topk × positions` 膨胀极易先 OOM。

---

## TRT-LLM / LMDeploy / Transformers 补充契约

1. **TensorRT-LLM PD 分离（`TRT-LLM@c9b18eef`）**

   - 分离 Context 与 Generation 资源池并允许两端独立并行（如 TP2 → PP2），以跨池 KV 传输、排队和布局转换代价换取消除 prefill/decode 干扰（检视设计仅限跨层 KV dtype 与 head 数同构的 decoder-only 模型，需 RDMA/NVLink）。
   - **反例警告**：**短 prompt、弱互联或池配比失衡时，PD 分离反而比混部更慢**。对比实验必须**冻结总 GPU 预算**，对比同卡数下的 colocated vs disaggregated goodput、TTFT、TPOT 和背压故障恢复。
2. **LMDeploy KV 量化（`lmdeploy@822dddb8`）**

   - INT4/INT8 为在线 per-head/per-token 非对称量化；**TurboQuant K4V2（`quant_policy=42`）仅支持 PyTorch 引擎、不支持 MLA 与投机解码、要求 head dim 为 2 的幂**。
   - **经典反例（省显存 ≠ 提吞吐）**：上游 H200 + `Qwen3-30B-A3B-Base` + ShareGPT（concurrency=64）实测中，切到 `quant_policy=42` 后输出吞吐反而从 **2186.7 降至 2027.0 tokens/s**，平均端到端延迟从 **5.888 s 升至 6.348 s**。因此必须在**显存充裕**与**显存受限**两种负载下分别验证，且必测长上下文检索质量。
3. **Transformers KV Cache 契约（`transformers@2126f65b`）**

   - `StaticCache` 虽支持 `torch.compile`，但按最大长度预占显存且对短序列 padded 位置引入无效计算；Quantized cache 在显存充裕的短上下文伤延迟；Offload 引入逐层传输开销。
   - **核心提醒**：Transformers 的 `cache_implementation` 仅管 HF `generate` API，**与 vLLM/SGLang 的 paged KV 管理器毫无关系**，绝不可混用配置心智。
