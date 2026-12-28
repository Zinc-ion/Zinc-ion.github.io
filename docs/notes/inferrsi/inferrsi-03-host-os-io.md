---
title: "InferRSI 03 · Host / OS / 内存 / 存储 I/O 与权重加载优化"
date: 2026-12-14
summary: "覆盖 fastsafetensors/mmap 权重加载、Python 宿主热路径剖析、Pinned Memory 异步传输三项义务、NUMA、cgroup v2 与存储 I/O 测量。"
tags:
  - "InferRSI"
  - "Host优化"
  - "权重加载"
  - "Pinned Memory"
  - "NUMA"
featured: false
order: 4
---
# InferRSI 03 · Host / OS / 内存 / 存储 I/O 与权重加载优化

> **来源说明**：本文为阅读与学习开源项目 [InferMatrixLab/InferRSI](https://github.com/InferMatrixLab/InferRSI) 及 [OpenRSI-AI-Infra-Bench](https://github.com/OpenRSI-Foundation/OpenRSI-AI-Infra-Bench) 过程中整理的结构化工程笔记，聚焦源码锚点与可验证避坑清单。

::: info
**定位与范围**：本篇系统提炼 InferRSI `systems/platforms/host/` 全部 5 份 Skill 及 `playbooks/optimization/weight-loading-optimization`。
**证据边界提醒**：原库 6 份 Skill 均标注 `status: candidate / empirical_validation: not_run`（源自 TensorRT-LLM、PyTorch v2.8、CPython 3.13、llama.cpp、fastsafetensors、fio/sysstat、Linux cgroup v2、MindIE-SD 等源码与官方文档），实操前需在目标机按核查清单验证。
:::


---

## 六大 Host / 系统层模块的职责边界

| **阶段 / 瓶颈归属** | **对应 Skill** | **解决的核心问题** | **一句话核心原则** |
|-|-|-|-|
| **启动 / 加载一次性开销** | `weight-loading-optimization` | 权重加载四维定位、mmap/mlock/dio、fastsafetensors bounce-buffer/GDS、跨 rank 分发 | 启动固定开销绝不摊入单请求延迟；逻辑 I/O ≠ 物理 I/O |
| **请求期 Python 热路径** | `host-overhead-optimization` | `line_profiler` 逐行下钻削减请求准备、调度、协调 CPU 开销 | 真值指标是服务吞吐（req/s），不是单函数耗时 |
| **主机内存与异步传输** | `host-memory-management` | pinned memory 驻留、CUDA 跨流同步三义务、CUDA Graph 边界、Python 3.13 GIL | GPU stream wait 不拦 CPU 写；`record_stream` 不建数据依赖 |
| **OS 放置与洁净环境** | `os-process-placement` | NUMA/CPU 绑核、线程环境变量、设备残留清理、环境 ERROR/WARNING 预检 | 亲和性变更 = 实验契约变更，必须重新定标 |
| **Linux 控制面配额隔离** | `cgroup-resource-controls` | cgroup v2 `cpu.max`/`weight`、`cpuset`、`memory.high`/`max`、`io.max` | 扩容不是效率；PSI 压力计数器本身不是应用瓶颈的因果证明 |
| **存储 I/O 测量与归因** | `storage-io-measurement` | `fio`/`iostat`/`pidstat` 负载匹配、缓存账本、伪饱和剔除、两层证据隔离 | 合成带宽 ≠ 应用就绪速度；单看 `%util`/`%iowait` 不能定存储瓶颈 |

---

## 权重加载优化（`weight-loading-optimization`）

### 四维加载定位与分账铁律

1. **四维定位**：从 **Source**（网盘/本地盘/内存缓存）、**Format**（逐张量读 vs 单一大文件）、**Placement**（先 Host 后 Device vs 直读设备）、**Duplication**（多进程/多实例重复读）四轴识别开销；四大杠杆：减读次数、减拷贝、并行剩余、复用常驻。
2. **启动固定开销 vs 单请求分账**：加载与 warmup 属进程级一次性开销（分母是 startup wall-clock），**严禁摊入 per-request E2E**。每条账目须同时记录 `start/end 打点 + bytes + access count + evidence`（用字节数 + 访问次数区分“数据太大”还是“往返太碎”）。
3. **Warmup 验收**：必须靠命中判据（cache-entry 数、graph-hit 计数、命中日志）而非仅看总耗时——shape 不匹配时会把错误的缓存项预热一遍。
4. **分片完整性**：`.incomplete` 是传输中标记而非损坏；结构完整 = 编号连续 **且** 对齐 `*.safetensors.index.json` 的 `weight_map`。

### 磁盘加载模式对比（`llama.cpp @ 3e390af`）

统一标志 `--load-mode {auto|none|mmap|mlock|mmap+mlock|dio}`（旧 `--mlock`/`--no-mmap` 已废止）：

| **模式** | **底层机制** | **权衡与致命坑** |
|-|-|-|
| **`none`** | 全量读入 RAM | 加载较慢但降 pageout；**唯一带精确进度**；**显存/内存 fit 探测必须强制 `--load-mode none`**（mmap 会扭曲空闲内存统计） |
| **`mmap`** | 文件页按需缺页 | 启动最快、提交 RAM 最低；内存压力下 OS 可换出；启用 NUMA 时关闭 eager populate 并整段切 `MADV_RANDOM` |
| **`mlock`** | 按最高已加载偏移增量加锁常驻，排除 lazy 张量 | 避缺页停顿但受 `RLIMIT_MEMLOCK`（`ulimit -l`）限制；**首次加锁失败会静默锁存并仅打 warning** |
| **`mmap+mlock`** | 零拷贝映射 + 锁页常驻 | 最大 RAM 承诺 |
| **`dio`** | 经 staging buffer 的 Direct I/O | 绕过 page cache，避免双缓存 |

- **Lazy mode**（`--lazy-mode on|auto|off`，默认 `auto` 针对 >4 GiB 张量）：依赖 mmap 按需读行，以磁盘重读换启动时间与 RAM。

### 高吞吐并行加载（`fastsafetensors @ 219e256`）

- **为什么弃用 mmap**：逐张量缺页打不满现代 NVMe；改为异步并行 file→device 拷贝 + DLPack 零拷贝惰性实例化（引用计数共享底层 device buffer）。
- **无 GDS 路径（Bounce-buffer）**：

  - 持久化 worker 池，每 worker 交替 **2 个 pinned host slot + 2 条 stream**，`pread` 与 H2D 重叠；
  - 块大小：`ceil(bounce_budget / (threads × 2))`（默认 budget `16 MiB`、threads `16`；经验起点：threads = GPU 所在 NUMA 物理核数，budget = 该节点总 L2）；
  - worker 绑至 GPU NUMA 节点；`O_DIRECT` 按文件系统决策（网盘/tmpfs/ramfs 保留 buffered 以利用内核 readahead）。
- **有 GDS / cuFile 路径（CUDA/ROCm 专属）**：

  - worker 分片 `cuFileRead` 直入显存（4 KiB 对齐及边界页合并；未对齐整文件需阻塞式设备内 `memmove` 修复）；初始化前须检查 `/dev/nvidia-fs0`；CUDA ≥ 12.2 容忍非 `O_DIRECT` fd。
- **张量就绪重叠与部分读**：I/O 在途即发布视图，消费端只等待覆盖该张量的已完成 DMA 前缀；按保留张量偏移做 4 KiB 合并过滤，EP rank 直接跳过非归属专家字节。
- **跨 rank 交付路由**：

  - 全副本：`get_tensor` → broadcast；
  - 切片：`get_sharded(name, dim)` → scatter（`block = ceil(shape[dim] / group_size)`，**注意并非只读本分片字节**，须核对布局）；
  - 流水线整张量：`iterate_weights()` 合并广播（默认 `16 MiB` / `64` tensors，减少集合通信次数但不省 payload；小 view 会钉住整段 coalesced 存储）。
- **OOM 分型与 Offload 改动面排序**：先分清**构造期 OOM**（用 meta-device + `to_empty`，降分辨率/CFG 无效）vs **推理期 OOM**；改动面排序：`batch size → resolution → CFG/flags → CPU/layered offload → TP → activation checkpointing`。
- **测量四阶段分报**：必须拆报 **`init / header / io / get`**，冷缓存须先 `posix_fadvise(POSIX_FADV_DONTNEED)` 或清 page cache；谨防 **7 类记账错误**（分母漂移、重复计数、异步分支内打点、跨窗口比绝对值、固定混入单请求、信未测段、跳过 warmup 命中检验）。

---

## 请求期 Python 宿主热路径优化（`host-overhead-optimization`）

- **前提**：先经 `host-overhead-profiling`（`nsys`）确认 CPU 确实是暴露瓶颈（`M3b > 0.05 && M3c > 0.50`）。`line_profiler` 只回答“CPU 时间花在哪”，不能证明 CPU 是瓶颈。
- **NUMA 敏感度**：多路主机（如 B300 级）把进程绑到 GPU 本地 NUMA 节点，仅减少跨 socket 访存就可能带来最高 **2×** 的 host 开销差异，跨轮对比必须锁定亲和性。

### 目标函数映射与 `line_profiler` 6 阶段迭代循环（默认 `MAX_ROUNDS=3`）

按 `nsys` 头号 NVTX 回退（绝对 µs/step delta）精准选定函数，而非死盯 `_prepare_tp_inputs`：

| **NVTX 操作** | **源码目标函数（TRT-LLM 参考）** | **典型热点** |
|-|-|-|
| `_prepare_tp_inputs` | `PyTorchModelEngine._prepare_tp_inputs` | 输入张量构造、metadata 拼装 |
| `_fetch_new_requests` | `ExecutorRequestQueue.fetch_new_requests` | 队列轮询、请求校验 |
| `broadcast_requests` | `PyExecutor._broadcast_requests` | TP 集合通信准备 |
| `_update_requests` | `PyExecutor._update_requests` | 状态同步、token 追踪 |
| `_schedule` | `RequestScheduler.schedule_request` | 调度策略评估 |
| `_sample_async` | `TorchSampler.sample_async` | logits 提取、采样 kernel 派发 |

1. **Profile + 强制下钻**：按绝对 Time（非仅 `% Time`）排序；若单行子调用占 **>80%** 时间，必须把其全限定路径加入 `TLLM_LINE_PROFILER_FUNCTIONS`（类方法用 `.`，独立函数用 `::`）下钻重采。
2. **16 类热点分级（Analyze）**：

   - **Critical**：`HOST_SYNC`（逐层 `.item()`/`.cpu()`）、`SYNC`（step 级同步）、`CUSTOM_OP`（启动前 view/slice/cast 链）
   - **High**：`GRAPH_BREAK`（破坏 CUDA Graph）、`ALLOC`（循环内 `zeros/empty/tensor/clone`）、`HOIST`（逐层重算 step 不变量）、`PYLOOP`（大集合 Python 循环）、`REDUNDANT_ITER`、`DEAD_WORK`
   - **Medium**：`CONTAINER`（热循环 dict/set 查找）、`FUNCALL`、`COMM`、`GIL`、`SERIALIZE`（`pickle`/`json`）
   - **Low**：`GC`、`COMPUTE`
3. **单步改动 → 强制单测（失败立即 `git checkout` 回滚）→ 同负载重采三联验证**：目标行耗时↓ + 函数 Total time↓ + **服务端真实吞吐（requests/sec）↑**。
4. **停止条件**：达轮次上限（3）；剩余均为 `COMPUTE`；连续 2 轮改善 `<5%`；进一步需架构级重写（Cython/SoA/DeepInfer 零开销延迟调度）。

---

## 主机内存、Pinned Memory 与异步 CUDA 传输（`host-memory-management`）

### 异步 CUDA 传输的三项独立义务（极易混淆）

`non_blocking=True` 只表示请求异步，**不承诺立即返回、不承诺与计算重叠、更不自动保证跨流安全**。正确实现必须同时满足以下三项彼此独立的义务：

| **义务** | **必须做什么** | **常见致命误解（它做不到的事）** |
|-|-|-|
| **1. 拷贝先于设备消费** | 同流顺序提交；跨流时在拷贝提交后调用 `consumer.wait_event(copy_done)` 或 `consumer.wait_stream(copy_stream)` | 在消费之后补 wait 无法修复提前读取脏数据 |
| **2. 主机载荷生命周期与防篡改** | H2D 完成事件到达前（需 CPU `event.synchronize()`）不得覆写/resize/释放源缓冲；异步 D2H 需同步后 CPU 才能读 | **GPU stream wait 绝不阻塞 CPU 写线程**；allocator 追踪也挡不住通过存活 Python alias 篡改源数据 |
| **3. 跨流设备存储生命周期** | 跨流使用须调 `device_tensor.record_stream(consumer)`，或把旁路流排回分配流再释放 | **`record_stream` 只管分配器复用安全，绝不建立 copy-to-compute 数据依赖** |

### 其他关键主机内存陷阱

- **Pinned Host Memory 缓存驻留**：PyTorch 通过 `cudaHostAlloc` / `cudaHostRegister` 锁页；离开 Python 作用域的 pinned 缓冲会进事件队列或缓存池，**不会立即归还 OS 物理内存**；`torch.cuda.empty_cache()` **不是**通用主机池刷新手段。
- **CUDA Graph 边界**：图捕获要求地址稳定、长生命周期 I/O 且**捕获期间严禁任何 CPU/GPU 同步**——因此含 CPU `event.synchronize()` 或逐次分配的 eager 复用槽（`PinnedTransferSlot`）**不能**直接拿去捕获 CUDA Graph。
- **CPython 3.13 Free-Threading GIL**：不能凭 Python 3.13 版本号断定无 GIL——不兼容的 C 扩展会在 `import` 后静默重开 GIL！必须在 **import 全部应用依赖之后**用 `sys._is_gil_enabled()` 运行时检测。

---

## OS 进程放置与洁净环境预检（`os-process-placement`）

1. **亲和性三原则：先查、再绑、全程恒定**

   - 核查：`taskset -p <pid>`、`numactl --show`、`cat /proc/sys/kernel/numa_balancing`（`!= 0` 会伤害 NUMA 性能）。
   - 绑定到 GPU 本地节点：`numactl --cpunodebind=<node> --membind=<node> <cmd>`。
   - **单一权威机制**：不要同时混用手工 `taskset` CPU mask 和框架内置 NUMA 模式（`distribute`/`isolate`），二者混用顺序敏感且无保障。
   - **线程数拆分**：decode（generation）与 prefill（batch）最优线程数不同，且应与 HTTP 前端线程解耦；`OMP_NUM_THREADS` 模板值只是起点，绝非通用最优常数；关闭 `TOKENIZERS_PARALLELISM=false` 消除 fork 噪声。
2. **设备占用清理阶梯（慎用 `kill -9`）**

   - 先排除空闲设备上驱动自占的少量显存，避免误判被业务占用；
   - 清理顺序：优雅停业务 → `kill <PID>; sleep 3` 复检 → `kill -9` 仅最后手段（SIGKILL 易留连健康检查都查不出的隐蔽设备残留状态）。
3. **结构化预检与容器基础线**：区分 **ERROR（exit 1 必中止）** 与 **WARNING（记录）**；Docker 必配 `--shm-size=16g` 与 `ulimit -n 32768`（Linux 默认 1024 极易卡死多节点/高并发连接）。

---

## Linux cgroup v2 控制面审计（`cgroup-resource-controls`）

- **第一性铁律：扩容不是效率**——增大配额是在消耗宿主机共享容量，必须同时给出：(1) 配额停顿/争用证据、(2) 应用级指标结果、(3) 兄弟组（sibling）影响。**PSI 压力计数器本身不是应用瓶颈的因果证明**。

| **控制器** | **核心观测与对照** | **诊断逻辑与高频坑** |
|-|-|-|
| **CPU** | 对比 **`cpu.stat`** 与 **`cpu.stat.local`** + PSI | `cpu.stat` 不含祖先限流，`.local` 可能包含——**二者差值即祖先限流**；本组限流查 `cpu.max`，兄弟抢占查 `cpu.weight`（仅重分配份额不增总算力） |
| **Cpuset** | 对比请求值 `cpuset.cpus/mems` 与 **`.effective`** | 二者不一致说明祖先或热插拔静默改写了放置；修改 `cpuset.mems` 会触发昂贵且不完整的页迁移 |
| **Memory** | `memory.pressure` (PSI) + `memory.events` vs `.local` | **`memory.high` 触发回收/限流而不 OOM**；`memory.max` 触发 OOM；**`memory.low` 仅尽力保护而非硬保证** |
| **IO** | 先确认是 **块设备支撑（block-backed）** 流量 | `io.max` 限 BPS/IOPS；权重依赖 `iocost`/`BFQ`；buffered-write 记账依赖文件系统且**共享 inode 归因存在缺陷** |

---

## 底层存储 I/O 测量与归因（`storage-io-measurement`）

- **第一性铁律：两层证据严禁合并**——`fio`/`iostat`/`pidstat` 只测设备与系统 I/O，合成带宽提升只是**假设**，绝不能直接宣称缩短了模型启动时间或推理延迟。

### 推荐被动观测命令与核心语义陷阱

- **设备级**：`iostat -d -x -m -y -t <backing_device> 1 <count>`（**必须加 `-y`**，否则首行是开机以来累计均值；`rMB/s` 实际单位是 **MiB/s**；不要把分区和父盘重复累加）。
- **进程级**：`pidstat -d -r -u -w -H -p <PIDLIST> 1 <count>`（可加 `-t` 看线程）。

### 必避的 6 大指标误读与 `fio` 规范

1. **伪饱和指标（`%util` 与 `%iowait`）**：**`%util` 近 100% 仅对串行盘代表饱和，对并行 RAID 和现代 NVMe SSD 失效**；**`%iowait` 只是存在未完成磁盘 I/O 时的 CPU 空闲时间**。二者单独均不能判定存储瓶颈，必须联合吞吐、`aqu-sz`、`await`、进程读字节和 `major fault` 佐证。
2. **进程等待指标混淆**：`pidstat` 的 **`%wait` 是等 CPU 调度时间**（不是磁盘 `await`）；**`iodelay` 单位是 clock ticks（非毫秒）**；只有 **`major fault`** 才走磁盘页加载，`minor fault` 不读盘。用 `%wait` + involuntary csw 区分 CPU 调度压力 vs 磁盘阻塞。
3. **`fio` 达成深度陷阱**：同步引擎下 `iodepth > 1` 通常无效，Linux buffered `libaio` 也常达不到请求深度——必须核查 `fio` 输出的 **achieved depth 分布**。
4. **冷缓存误判**：`direct=1` 不代表物理设备缓存冷，`invalidate` 不证明所有缓存层皆冷；每轮实验必须打 `warm / cold / unknown` 标签。
5. **单位与延迟口径**：`fio` JSON 带宽单位是 **1024 B/s**；异步 `completion latency` 算到 `fio` reap 时刻，不是裸介质服务时间。
6. **只读 `fio` 安全红线**：必须先观测真实 loader 再匹配模式/块大小/并发，严禁照搬 `examples/aio-read.fio`（128 KiB 随机读）；强制 `--readonly` + `allow_file_create=0` + 指向已存在常规文件，且切记只读压测仍会争抢带宽并污染缓存状态。
