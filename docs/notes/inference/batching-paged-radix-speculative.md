---
title: "LLM 推理核心机制：Continuous Batching、PagedAttention、RadixAttention 与投机解码"
date: 2026-12-16
summary: "从单请求生命周期出发，串联连续批处理调度、vLLM PagedAttention、SGLang RadixAttention、张量并行与投机解码原理。"
tags:
  - "Continuous Batching"
  - "PagedAttention"
  - "RadixAttention"
  - "投机解码"
featured: false
order: 4
---
# LLM 推理核心机制：Continuous Batching、PagedAttention、RadixAttention 与投机解码

## 一个请求的旅程

![图 1](/images/batching-paged-radix-speculative/img-1.png)

用户请求到 api server -》 前台处理 Tokenizer ，转换成token ids 装进UserMsg-》 传给调度器schedule，先检查长度是否超过上下文窗口上限，-》 推理引擎执行 engine -》 deTokenizer -》api 返回


#### scheduler 负责什么

scheduler 是调度层，核心职责是：

- 请求排队与优先级：管理等待队列和运行队列。
- 动态组 batch：根据可用显存、请求优先级、prefill chunking 约束，决定哪些请求进入本轮 batch。
- KV Cache 显存分配：判断显存能否容纳请求的 KV Cache，不能则等待。
- 前缀缓存管理（RadixAttention）。
- 请求生命周期管理：包括 finished / aborted 等状态迁移。

scheduler 的输出是 ScheduleBatch——本轮要参与 prefill 和/或 decode 的请求集合及各自的计算形态。

#### engine 负责什么

engine 是计算层，核心职责是：

- prefill：处理新请求的 prompt，建立上下文 KV Cache。
- decode：基于已有上下文，每步生成后续 token。
- 模型前向 + 采样：输出 logits，再由采样器选出 next token（greedy 或带温度采样）。
- 多卡协同：在张量并行等场景下，各 rank 的 engine 通过集合通信共同完成一次前向。

简言之：scheduler 决定“算谁”，engine 负责“怎么算” 。

#### 它们是否必须位于不同进程？

不是必须的。 文章明确以 mini-sglang 为例：scheduler 与 engine 放在同一个进程，scheduler 直接通过函数调用调用 engine，“模块边界不一定就是进程边界”。

但在生产级 SGLang 的多进程架构中，scheduler 通常作为独立子进程存在（与 TokenizerManager、DetokenizerManager 并列），而 engine（ModelRunner）运行在 scheduler 进程内部，负责 GPU 前向。也就是说：

- 逻辑上：scheduler 和 engine 是两个职责清晰的模块，可以同进程。
- 部署上：SGLang 的常规多进程模式把 scheduler 放到子进程，是为了隔离 CPU 调度与 GPU 计算、规避 GIL、做故障隔离和独立扩展。


## 连续批处理（Continuous Batching）与调度

问题：

![图 2](/images/batching-paged-radix-speculative/img-2.png)

传统一组请求生成长度长短不一，所有请求都需要等待最长哪个完成才能进入下一批请求的处理，造成大量资源浪费

生成任务尤其容易遇到这种情况，因为 prompt 长度各不相同，实际输出长度也事先未知。`max_tokens` 只是输出上限，请求可能提前生成结束标记。很难在开始前把所有请求排成“恰好一起结束”的组。因此我们说，固定batch的局限性主要在于 任务长度的不一致，无法用固定的batch大小打包多项任务一起结束。


解决方案：

连续批处理把调整 batch 的时机放在模型执行的轮次之间。

一轮结束后，调度器保留还需要继续生成的请求，移除已经结束的请求，并在资源允许时接入新的请求。新请求不必等待原来那一整组全部结束。

这里的“连续”不表示能在一个正在执行的 GPU 算子中途塞入请求，也不表示每轮一定有新请求加入。它描述的是：batch 的成员可以随着请求到达和完成不断变化。

这也不改变单条请求的自回归依赖。普通 decode 仍需先产生当前 token，才能用它计算下一个 token；变化的是，下一次执行时可以与另一组请求一起计算。

![图 3](/images/batching-paged-radix-speculative/img-3.png)

但是引入下一组的请求到这一组中途执行会产生其他调度消耗，比如这里slot2中B的处理就暂停了一轮

是否是因为prfill和decode阶段的冲突问题导致的？


> 这里的每轮我理解是每个token的产生是一轮，包括prefill阶段的一个kvcache的产生  


调度方面主要只有4轮

- 接受消息
- 选择batch
- 执行模型
- 处理结果


#### prefill和decode之间还存在许多调度策略

比如谁更优先，将决定性能指标中TTFT和ITL的表现


还有就是分块执行中，是否要在prefill块间插入decode块也是一个选项


最后就是batch间切换问题，正常感知上一个batch处理完要么是达到了生成长度上限，要么是收到eos


#### 处理检查


#### KV Cache 要留余量，才能不烧心

显而易见的是：相同数量的请求，显存需求却可能差很多。一个 10000-token prompt 需要保存的 KV，远多于一个 100-token prompt。因此，即使有空槽位，也要检查 C 所需的 KV 能否放下。

还要考虑 C 开始回答之后的增长。prefill 为输入建立 KV Cache；随后的 decode 继续计算新 token 的 KV。如果接入 C 时把剩余容量全部用来存 prompt，后面就可能没有空间继续生成。B 还没结束，它后续生成所需的空间也要算进去。

mini-sglang 为新请求估计的需求是：尚未缓存的输入长度，加上最大输出长度。再加上其他请求的预留估计，检查可用 KV 容量是否足够。例如：

| 需要考虑的部分 | Token 数 |
| --- | --- |
| C 尚未缓存的输入 | 768 |
| C 最多生成的输出 | 256 |
| B 等其他请求的预留估计 | 1024 |
| 合计 | 2048 |

如果缓存管理器报告的可用容量只能再容纳 1800 个 token 位置，C 就要继续等。这里按 token 位置计算容量，是因为每个位置都需要存储各层对应的 K/V；具体占多少字节，取决于模型和缓存精度。

![图 4](/images/batching-paged-radix-speculative/img-4.png)


*图 4. 接入前的三项检查与 KV 容量估计*

这个估计把最大输出长度也算进去，即使请求最终可能提前结束。它会限制当前能接入的请求数，为后续生成留出容量。实际 KV 页仍然按计算需要分配；分页和可回收缓存的核算留到第 7、8 章。


长prefill可以进行分块处理


`PrefillAdder` 分别检查以下约束：

| 约束 | 源码中的检查 | 含义 |
| --- | --- | --- |
| 请求槽位 | `table_manager.available_size` | 是否还有请求表行可分配 |
| 本轮计算预算 | `token_budget` | 本轮还能处理多少个 prefill token |
| KV 容量估计 | `estimated_len + reserved_size` | 为新请求及运行中的请求预留多少 token 空间 |

#### 总结

固定批处理容易让短请求结束后留下的容量无法及时服务新请求。连续批处理把调整成员的时机放到轮次之间，让未结束的请求继续推进，新请求在资源允许时接入。

调度器为此维护等待队列、decode 运行集合和本轮 batch，并分别检查请求槽位、prefill 预算与 KV 容量。新请求完成 prefill 后才能进入普通 decode；结束与取消则触发状态更新和资源回收。

本版本 mini-sglang 采用 prefill 优先，支持分块 prefill，但不保证块间插入 decode。理解这些策略对首 token 延迟、token 间延迟和吞吐的影响，再进入代码篇追踪具体实现。


## Paged KV Cache 与内存管理

问题：分页机制要解决的核心矛盾——**显存按需高效分配（非连续） 与 Attention 计算需要完整 K/V 序列（逻辑连续） 之间的冲突。**


显存预分配造成的浪费问题

![图 5](/images/batching-paged-radix-speculative/img-5.png)

动态扩展长度问题


![图 6](/images/batching-paged-radix-speculative/img-6.png)

其实还是os学的分页处理，新增维护一个页表，按页分配，使得逻辑上连续，物理上离散，减少碎片


#### 核心概念与层级关系

现代推理引擎通常将每个序列的 KV Cache 划分为固定大小的 KV Block（逻辑块），每个 Block 存储固定数量 Token 的 Key 和 Value 向量。常见默认 Block 大小为 16 个 Token，也支持配置为 32 或 64。以 16 为例，一个 2048 Token 的序列需要 128 个逻辑块，但这些块在物理显存中无需相邻。

Block（物理块） 是显存分配与管理的最小单元。推理引擎初始化时会根据可用 GPU 显存确定物理块总量，并将显存划分为固定数量的物理块。所有物理块大小相同、完全等价，任何一个空闲块都可以被任何请求使用。

Slot（槽位） 是物理块内部的微观存储单位，对应单个 Token 在某个 Block 内的存储位置。

Block Table（块表） 是连接逻辑视图与物理视图的桥梁。它本质上是每个请求维护的一个映射数组：记录该请求的第 $i$ 个逻辑块对应哪个物理块。Block Table 在 CPU 和 GPU 上各维护一份。CPU 端用于调度器的分配决策，GPU 端供 Attention 内核在计算时实时查表。

三个概念的层级关系可以总结为：

Token ->（逻辑块号, 块内偏移）-> Block Table ->（物理块号, Slot）-> 实际显存地址

其中，逻辑块号由 Token 的绝对位置除以 Block 大小计算得出；Block Table 负责将逻辑块号翻译为物理块号；Slot 则确定该 Token 在物理块内的精确偏移。三者协同，使得序列在逻辑上保持连续视图，而物理存储可以完全离散。


## PagedAttention （vllm）

并没有改变什么算法，主要是flash atten + online softmax，改变的只是底层读写运算逻辑，而不是上层算法层面

所以paged atten就是在上述paged kv上发展而来

PagedAttention：在非连续 KV 上做 Attention

#### 核心思路：将attention 计算按照kv block粒度拆解，进行分块拆分，逐块读取


外循环对于每个query 块i， 内部循环遍历每个kv块 j


#### 同时另外核心机制就是借助 online softmax实现的分块attention计算

跨块累积：由于 Softmax 的指数和与加权输出不能在不同基准下直接相加，不能简单地将各块的计算结果相加。PagedAttention 借助在线 Softmax（Online Softmax） 技术，维护三个运行统计量——当前最大值 mi、指数和 ℓi 以及加权输出 Oi——并在每读取一个新块后更新这三个统计量，从而将各块结果正确合并。


具体简单理解就是因为正常softmax 减去最大值来进行安全softmax，但是如果进行了分块后，我们只能知道当前块内的最大值，所以选择先正常用块内最大做，然后记录最大值，当下一块来时进行比较，如果存在更大的话，就对前面结果分子分母同时成一个差值（历史最大减去当前最大）（指数乘法相当于在指数上做加减，这样就保持了减去相同最大值） 所有块计算结束后再统一进行归一化

![图 7](/images/batching-paged-radix-speculative/img-7.png)


PagedAttention 将在线 Softmax 与分块读取相结合。每个逻辑块被独立处理，块内执行标准的 Attention 计算（使用块内的局部 Softmax），块间通过在线 Softmax 的合并公式正确累积。由于：

1. 块内计算是标准的 Attention（在局部范围内），数学上正确；
2. 块间合并使用在线 Softmax 的精确递推公式，数学上等价于全局 Softmax；
3. 块与块之间的分界不改变任何 Token 的 q 、 k 、 v 值，也不改变它们之间的相对位置关系；

因此，最终输出与连续内存上一次性计算的 Attention 结果在数学上完全等价。数值上可能因浮点运算顺序的差异产生微小偏差（如舍入误差），但这是在可接受的精度范围内，且不改变算法的正确性。


PagedAttention 仅改变了 K/V 的内存寻址方式，未改变算子内部的数学运算逻辑。无论是块内计算还是跨块合并，所使用的数学公式与标准 Attention 完全一致。PagedAttention 的魔法不在于发明了新的数学，而在于让标准的数学运算可以在非连续的内存布局上正确执行。

| 标准 Attention | PagedAttention |
| --- | --- |
| 在连续 K/V 矩阵上计算 | 通过 Block Table 查表，按块 Gather K/V |
| 一次 Softmax 归一化 | 在线 Softmax 分块递推归一化 |
| 一次矩阵乘法 | 逐块矩阵乘法 + 运行式累积 |

## RadixAttention （sglang）

聚焦问题

不同请求间的kvcache是否能够复用->前缀kv cache

使用前缀树和LRU算法，来实现不同请求间的prefix cache 复用

感觉很对，尤其针对当前agent的系统prompt，通常在不同请求间重复出现的部分很多，因此可以大量复用


#### 为什么只能复用前缀，而不能复用任意位置的片段？

这是由于attention机制导致的

因为从第一层注意力产生的qkv开始，其中每一个hi 都是由前面每一个token计算得来，因此只要前缀中有不同，就会导致当前的不同，注意力机制会让隐状态包含上下文中当前token左侧的语义信息，因此只能复用前缀


#### RadixAttention 的核心数据结构是 Radix Tree

将各请求的 token id 序列组织为压缩前缀树，使相同前缀仅对应一份 KV Cache。这个结构在 Scheduler 中支持高效前缀匹配与策略调度，显著提升缓存命中率并降低显存占用。


具体不是一个token一个节点，这样太耗费资源，采用一段token一个节点，只在分叉时split

| 结构 | 边标签 | 长单分支路径 | 前缀场景代价 |
| --- | --- | --- | --- |
| 普通树 / 自定义树 | 无统一约束 | 取决于具体实现 | 难以直接保证高效最长前缀匹配查询 |
| 逐 token Trie | 1 个 token | 每个 token 一个节点 | 逻辑简单，但节点与指针开销大 |
| Radix Tree | 一段 token | 压缩为一条边 / 一个节点 | 节点少；仅在真正分裂时需要 split |

 **Radix Tree 将连续无分裂的 token 序列压缩进单条边，只在真正需要分裂的地方创建结构节点，因此更适合 Prefix Cache 的场景。**


![图 8](/images/batching-paged-radix-speculative/img-8.png)


```Python
class RadixTreeNode:
    def __init__(self, key_fn: KEY_FN) -> None:
        self._parent = None
        self.children = {}       # 子节点字典
        self.key_fn = key_fn     # 从 key tensor 提取“子节点序列索引”的函数
        self.ref_count = 0       # 引用计数
        self.uuid = counter
        self.timestamp = tic or time.monotonic()  # 节点访问时间戳

        self._key: torch.Tensor
        self._value: torch.Tensor
        self._length: int
        
```

需要注意的是：

- `len(node.key) == len(node.value)`：每个逻辑 token id 都有对应的物理缓存位置，K/V 一一对应；
- 在节点的 `init` 中，`_key`、`_value`、`_length` 仅做类型注解，不赋实际值，后续通过专门方法赋值，方便在新节点加入或匹配过程中的节点分裂时灵活设置内容；
- 根节点为空，不保存任何信息；每个节点则通过简单递增的整数生成唯一的 uuid 来进行区分。

代表的完整 token id 序列是从根到该节点路径上所有 `_key` 的拼接，对应的物理缓存位置则是同一路径上所有 `_value` 的拼接。


#### 主要流程分为3步

![图 9](/images/batching-paged-radix-speculative/img-9.png)

- 新节点加入：请求都需要添加新的节点和物理槽位，第一个请求直接挂在根节点后面，后续请求来了后和已有节点的token id进行最长前缀匹配
- 最长前缀匹配：每次请求来了后进行一次匹配，然后前缀匹配结束处进行分叉，共同的前缀共用物理槽位以及kv cache
- 节点分裂：以请求 A 为例，原来的 `[101, 11, 12, 21, 22]` 最后被拆成 `[101,11]` 与 `[12]`、`[21,22]`。


RadixTree不直接保存真正的kv数据，只是保存指向kv cache pool的指针


#### Radix Tree 与 KV Cache Pool 的联系

在建立 Radix Tree 与 KV Cache Pool 的联系时，有三类关键数据对象发挥着重要作用：

| 对象 | 保存内容 | 所在位置与作用 |
| --- | --- | --- |
| Radix Tree 的 key | token id 序列 | 逻辑索引，用于判断两个请求是否共享前缀 |
| Radix Tree 的 value | token slot / page indices | 地址索引，指向 KV Cache Pool 中对应的存储位置 |
| KV Cache Pool | 每一层的 K、V 张量 | GPU 上真正参与 Attention 计算的数据 |

*注：为了便于管理 KV Cache 的存储，通常会把 K/V 进行分页存储。SGLang 的相关实现正是采用了这种方式*。

需要注意的是 Radix Tree 本身并不保存巨大的 K、V 张量，它只维护 token id 序列与物理地址之间的映射关系。

接下来通过一个具体示例，说明 Scheduler 如何借助上述映射关系实现 KV Cache 的高效管理。


## Radix 注意力请求生命周期

请求到来后，完整生命周期如下


#### match产生候选信息

与当前Radix Tree做前缀匹配，生成handle信息，其中包括指向的数节点，当前匹配长度，handle 相当于一把“钥匙”：记录“我匹配到了哪个节点、锁定了多长前缀序列”，为后续 page table 写入与 lock/unlock 提供信息。


但这不代表已经安全持有，因为匹配后没有对这些页加锁，所以他们可能被淘汰掉，


#### Schedule进行调度

在 mini-sglang 中，调度按 pending_list 的到达顺序依次尝试添加请求，直到 token budget 或资源不足为止，没有 prefix-aware 的复杂策略。

而在完整 SGLang 中，调度器会比较命中长度、后缀长度与资源需求。SGLang 的**调度策略分为两类**：

- **前缀感知**：lpm、dfs-weight、hrrn、shortest-prefill-first 等，**优先长共享前缀、按树 DFS 权重、或让更短未缓存工作先跑**；
- **不感知前缀缓存**：fcfs（先到先服务）、lof（最长输出优先）、random、routing-key 等。

这里假设采用 shortest-prefill-first，两者共享前缀相同，R1 未命中后缀更短（只需两个新槽位），于是优先选中处理 R1，R2 则是留在等待队列。调度阶段还可能做 in-batch 前缀检查，避免同一 batch 内重复计算相近前缀。


#### 对匹配到的候选进行lock加锁保护

Lock 把候选变成受保护的引用。R1 进入批次计算前，对匹配节点调用 lock 相关函数：

- 从该节点向根逐级 ref_count += 1 ；
- 对应 token id 序列从 `evictable_size` 移入 `protected_size`，并从可选淘汰叶子集合中更新状态。

共享前缀 [900, 10, 11, 12] 因此受到保护。命中前缀的索引写入请求的 page table，*但加锁本身只负责保护，不负责分配新的 page* 。


#### Allocate 为未命中部分只申请缺口

R1 的未命中后缀长度为 2，于是从 free list 分配 [p6, p7]，page table 变为 [p0, p1, p2, p3, p6, p7]。若空闲不足，分配器会先请求 CacheManager ，拿到一定量的释放物理空间后再继续分配。

*注：这个过程中不会重新申请已经命中的 [p0, p1, p2, p3] 物理空间*。


####  Insert 把新计算结果变成共享缓存。

Prefill 完成后，用 R1 的 token id 序列与 page table 更新树。已有的 S 节点继续复用，只在其下新增：

[31,32]→[p6,p7]

这一步写入的是 token id 到物理地址的索引，不会复制 S 的 KV。若 insert 发现部分前缀已在树中（竞争态），会对请求侧重复占用的索引立即做 free，避免池里留双份造成内存泄漏。

#### Unlock 与请求结束处理。

完成 R1 的计算后，对匹配路径调用 unlock 的相关函数（ref_count -= 1）：

- 若某节点 ref_count 降为 0 ，则它直接变为可淘汰状态（进入 evictable_size）；
- 若 ref_count > 0，说明还有其他请求在用，不能被淘汰。

此时，对应的前缀部分引用次数变成 0 ，也不会被立即从共享前缀树中摘除以及释放相应的物理槽位。

#### 空间不足时的 evict 与请求结束后的 free

- evict（空间不足时）：当后续请求（如 R2）分配时发现 free 不够，调用 `prefix_cache.evict`。它只会挑选当前**引用次数为 0 的叶子节点**，按策略从树中摘除，并把对应 page 索引物理空间归还。（例如此时若 [31,32] 节点已无引用，就可能被选中，[p6, p7]对应就会被释放）
- free（无策略归还）：

  - Insert 阶段发现竞争态重复 page 时立即 free；
  - 请求真正结束时，只 free 无法再加入树的非共享 token 序列，为了给处理其他请求腾出空间。

成功共享的前缀 page 不会在请求结束时被 free，只会 unlock ，等待后续空间压力触发或者淘汰机制 evict 才会被释放。

*注：SGLang 的 `evict` 会按优先级摘除当前引用次数为 0 的叶子节点，并直接释放其物理空间；而 mini-SGLang 中的 `evict` 仅负责按策略摘除 `ref_count == 0` 的叶子节点并返回对应的物理索引 tensor ，实际释放空间则是由调度层完成*。

整个过程可以概括为：

![图 10](/images/batching-paged-radix-speculative/img-10.png)


那么整个流程看下来，Prefix Cache 的“命中”只是生命周期的起点，还需要以下步骤：

- Match 负责找到地址；
- Lock 负责保证地址在使用期间有效；
- Insert 负责把新结果加入共享索引，并回收重复占用的 page；
- evict 与 free 决定 page 占用的物理空间是否被释放。

*注：Prefill 和 Decode 使用同一张 page table 。默认会把 finished 时的 prompt+output 写入 Radix Tree，并通过 prompt 边界 split 方便后续按需淘汰生成部分，并非“只缓存 prompt、Decode 一律私有直接归还”*。

Prefix Cache 管理的实现思路可以参考[代码分析](https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part2/%E7%AC%AC8%E7%AB%A0_RadixAttention%E4%B8%8E%E5%89%8D%E7%BC%80%E7%BC%93%E5%AD%98_%E4%BB%A3%E7%A0%81.md)。

此外，SGLang 最新的 Unified Radix Cache 进一步优化了 KV Cache 管理（支持混合注意力模型），具体设计思路请参考这篇[文章](https://www.lmsys.org/blog/2026-08-11-unified-radix-cache)。


一句话概括 Radix Tree 与 MHAKVCache 的核心就是——Radix Tree = 索引（token id → 物理槽位）；MHAKVCache = 真正存放 KV 的显存池。


## 多进程与张量并行

#### GIL 的本质：纯 Python 代码的“单线程天花板”

GIL 是 CPython 解释器中的一把全局互斥锁，它强制同一时刻一个进程内只有一个线程能执行 Python 字节码。这意味着，即使你开了多个线程，纯 Python 的 CPU 密集型工作也只能轮流执行，无法利用多核并行。多线程只有在执行会释放 GIL 的阻塞 I/O 或原生扩展时，才能实现有限重叠，对纯 Python 逻辑本身没有并行加速效果。


#### 传统框架中比如vllm sglang的多进程组件通常包括

1. Api server 用于接受发送请求
2. Tokenizer process 用于进行文本token化
3. DeTokenizer process 用于将token转化成文本
4. Schedule process 用于执行进程调度 ，包括设备绑定，内存调度，动态批处理，kvcache 分配
5. Engine process 用于将被schedule选中的进行执行相应的prefill或decode程序，负责模型前向计算，权重加载，跨rank通信


#### Tensor Parallelism（张量并行，简称 TP）

是一种模型并行策略——将模型中同一层权重/词表切分到多个 rank 上，让这些 rank 共同完成同一批输入的计算。以线性层计算为例：

- 单卡：完整矩阵乘法 Y=XW 。
- 多卡：权重矩阵按 列 (输出维度)或按行 (输入维度) 切分。每张 GPU 只持有一部分权重，计算局部结果后，在需要的位置通过 All-Reduce、All-Gather 汇总完整结果。

对一个请求来说，它的每一个 token 都由整个 TP 组协同计算得到，所有 rank 始终处理相同的 batch 这一点可以通过 Multi-process 保证。


### 通信与切分

把模型分到多张 GPU 上，需要同时满足两个条件：各 rank 在同一步处理相同输入，且局部结果能还原原模型运算——前者靠调度与通信协调，后者靠切分规则和张量通信保证；若模型能放入单卡，则无需切分与跨 rank 通信（无数据面），直接加载完整权重即可。

#### 通信：对齐任务、合并结果

单 rank 运行时，API Server、分词 worker、Scheduler 之间仍需要进程间通信。TP 大小大于 1 后，还增加了 rank 之间的请求协调和 GPU 张量通信。

1.控制面：让各 rank 在同一步执行对应的任务（保证执行一致性）

在本章对应的 mini-SGLang 实现中，主要使用两类机制：

- ZeroMQ（ZMQ）：在 API Server、分词与反分词 worker、rank 0 Scheduler 之间传递请求、token ID、采样参数及生成结果。多 rank 时，rank 0 还通过 ZMQ 的发布/订阅机制向其他 Scheduler 广播请求消息。
- Gloo CPU 进程组：通过 `torch.distributed` 创建，用于启动时的 barrier、PyNCCL 初始化时的 NCCL Unique ID 广播，以及运行时每轮非阻塞接收消息的数量同步等。

因为各 rank 处理速度可能不同，如果让所有 rank 都直接与 Tokenizer/Detokenizer 通信，容易造成消息错乱。因此只有 rank0 负责对外通信，其他 rank 从 rank0 接收信息。

2.数据面：交换模型计算中的 GPU 张量（保证结果正确性）

NCCL 是 NVIDIA 提供的 GPU 集合通信库，mini-SGLang 的 PyNCCL 是对 NCCL 的封装。默认多卡路径启用 PyNCCL（可用 `--disable-pynccl` 回退到 PyTorch 的 NCCL 后端）。两种常见操作是：

> 参考图示：[TP=8 的数据交换例子（zero-to-sglang）](https://github.com/datawhalechina/zero-to-sglang/raw/main/course-material/ch/part2/images/9-1-TP=8%E7%9A%84%E6%95%B0%E6%8D%AE%E4%BA%A4%E6%8D%A2%E4%BE%8B%E5%AD%90.png)

*图 1. TP=8的数据交换例子*

- All-Reduce：将各 rank 的张量按指定规则归约，并让所有 rank 都得到归约结果。Row Parallel 线性层使用求和：
- $Y = Y_0 + Y_1 + \cdots + Y_{p-1} $
- All-Gather：收集各 rank 的张量分片，让所有 rank 都得到收集后的结果。例如，LM Head 可以据此按词表顺序拼接 logits（经过 softmax 后得到概率）：
- $Y = \mathrm{cat}(Y_0,Y_1,\ldots,Y_{p-1}) $

如果在需要通信的位置（例如 Row-Parallel 部分线性层之后、或最后词表概率输出时）缺少对应的跨 rank 集体通信，后续计算拿到的就不是原模型应有的结果，最终输出会出现严重偏差。

简单来说两种通信方式：控制面保证“大家在做同一件事”，数据面保证“大家算出的结果能正确合成”，两者缺一不可。


## SD投机解码

#### 学习路线：

基础 SD 与正确性 → 最小链式实现 → N-gram → Medusa 概念 → MTP／EAGLE-3 → 框架集成与测量 → DFlash → DSpark／EAGLE-4。

#### MTP（Multi-Token Prediction）

https://zhuanlan.zhihu.com/p/18056041194


#### decode串行依赖

decode阶段只能串行执行，因为后续token的生成依赖于当前token的产生作为前置依赖


speculative decoding的收益主要来源于在低并发场景中提高GPU利用率，如果本身并发就很高GPU很满，那么开启speculative decoding不一定能带来性能收益


投机解码的做法是先给出一份候选序列，让目标模型有具体的输入可以计算：

- 目标模型（Target Model）：原本用于生成回答的模型，决定最终输出所遵循的规则，一般比较大，参数量更多。
- 草稿模型（Draft Model）：以较低成本提出候选，希望尽量接近目标模型的选择，一般比较小。


当串行调用的成本 < 草稿模型的起草成本和目标模型的验证成本时，那还不如不用sd


具体做法就是草稿模型通过低成本来自回归预测多个token，然后让目标模型进行并行验证


#### 为什么目标模型可以一次验证多个位置

其实就相当于进行了一次prefill计算

关键点在于

**为什么 y1 还没最终接受，也能先算 y2 的验证分数？**

因为目标模型看到的输入是候选串本身：

[x, y1, y2, y3]

对目标模型来说，$y_1, y_2, y_3$ 只是已经给定的 token，和 prefill 里的 prompt token 没有本质区别。它不知道也不关心 $y_1$ 是“草稿候选”还是“已确认 token”。

目标模型用一次前向 + 因果掩码会得到：

- 位置 x的输出：p(⋅∣x)，用来验证 y1；
- 位置 y1 的输出：p(⋅∣x,y1)，用来验证 y2；
- 位置 y2 的输出：p(⋅∣x,y1,y2)，用来验证 y3；
- 位置 y3 的输出：p(⋅∣x,y1,y2,y3)，如果全接受，用来采样额外 token。

因果掩码保证：y1 位置只能看到 x,y1，看不到 y2,y3。所以这些输出和串行生成时对应位置的结果完全一致。

因此，在 y1 是否被接受还没有判定之前，目标模型完全可以先算出 p(⋅∣x,y1)，从而给 y2 打分。这只是计算“假如 y1 被接受，那么 y2 的目标概率是多少”。


#### 但是验证上还是要串行接受

因为只有得知y1正确了才会接受y2，不会先接受y3后接受y2


本质上就是先假设当前验证的yi 前面的token都正确，然后看yi是否正确，**因此最终接受的输入是截断到第一个错误之前，就算后面是对的也不接受**


#### 验证方法1：贪心验证（只保留连续一致的部分）

感觉这里说的其实是采样规则，具体就是目标模型进行一次推理采样logits最大的token作为答案


因此，我们关心的是从第一个候选开始连续接受了多少个，不能把被拒绝位置之后的匹配计入接受长度。在相同数值计算和并列最大值处理规则下，这种贪心验证每次提交的都是目标模型本来会选择的 token，因此可以与目标模型单独贪心生成保持一致


#### 验证方法2：随机采样验证（保持目标分布）

就是按照概率分布进行采样，比如核采样，topk，随机验证要保持的是**目标模型的输出分布**

设同一前缀下，目标模型的采样分布为 p，草稿模型的采样分布为 q，两者使用相同含义的 token ID。从 q 中抽出候选 y 后，以如下概率接受：

![图 11](/images/batching-paged-radix-speculative/img-11.png)

如果草稿提出 y 的概率不超过目标所需的概率，就全部接受；如果草稿过于偏爱它，就拒绝其中一部分。首次拒绝后，从归一化的正残差中抽取纠正 token：

![图 12](/images/batching-paged-radix-speculative/img-12.png)

这一步把概率补给草稿分布中概率低于目标分布的 token。例如，目标对 A、B 的概率为 p=[0.4,0.6]，草稿为 q=[0.8,0.2]：

| 候选 | 提出概率 | 接受概率 | 直接接受的概率贡献 |
| --- | --- | --- | --- |
| A | 0.8 | 0.5 | 0.4 |
| B | 0.2 | 1 | 0.2 |

剩余 0.4 的概率进入拒绝分支。正残差为 [0,0.4]，所以拒绝后只能补出 B，最终得到 [0.4,0.6]，正好回到目标分布。若拒绝后直接从 p 重抽，就会再次增加 A 的概率，破坏这一结果。

![图 13](/images/batching-paged-radix-speculative/img-13.png)

传统的top p 采样，top k采样就是上面的方法2，随机采样验证，应用这些规则后，使用各自实际采样、已归一化的 p、$q$ 进行上述验证；它们不需要各自对应一套新的接受流程。


选择哪种验证方法，取决于目标模型原本采用的生成策略。 投机解码要加速这套策略，同时保持其输出规则：

| 比较项 | 贪心验证 | 随机采样验证 |
| --- | --- | --- |
| 什么情况下选择 | 目标原本就采用贪心解码，希望每步都取最大概率 token。例如，在固定贪心策略的回归测试中，对比开启投机前后的输出 | 目标原本按概率采样，希望保留输出多样性。例如，创意写作或一次生成多个候选答案时，采用温度、Top-k、Top-p 等采样设置 |
| 为什么 | 目标每步有确定的选择，直接比较候选是否一致即可，无需额外进行概率校正 | 多个 token 都可能是合法输出，只接受最大概率 token 会丢失多样性；需要用接受概率和拒绝校正保持目标分布 |
| 接受候选的依据 | 与目标的最大概率选择相同 | 按 $\min(1, p(y)/q(y))$ 接受 |
| 首次拒绝时如何纠正 | 选择目标的最大概率 token | 从正残差分布采样 |
| 保持的结果 | 相同计算与并列值处理规则下的贪心序列 | 目标的采样分布；不保证相同 seed 下逐 token 相同 |

#### 注意下一轮从哪开始

如果草稿长k，接受a个，最终是能提交a+1个，因为第a+1个虽然被拒绝，但是目标模型已经产生了a+1正确答案，可以直接用


如果全部接受的话那就甚至能提交k+1个

草稿提出的 EOS 需要验证，被拒绝的 EOS 不会直接结束请求；正式输出 EOS 或达到长度上限时停止，即使还有候选或 bonus，也不能继续追加。


#### 什么时候投机解码能加速

#### 比较每个有效输出 token 的成本

前面解释了为什么可以减少目标模型的调用次数，但一次投机包含起草、验证和状态更新。把这些成本合在一起，才能判断是否划算：

![图 14](/images/batching-paged-radix-speculative/img-14.png)

其中，$T_{\mathrm{round} }$ 是一整轮投机的耗时，$\mathbb{E}[m]$ 是每轮平均正式提交的 token 数，包含纠正或 bonus token。忽略起止阶段后，只有这个平均成本小于普通 Decode 生成一个 token 的耗时，才有机会加速。

例如，普通 Decode 每步耗时 10ms，投机一轮共耗时 16ms，平均提交 3.2 个 token，则平均每个 token 花 $16/3.2=5$ms，对应约 2 倍的 Decode 加速。如果平均只能提交 1.2 个 token，每个 token 约花 13.3ms，反而更慢。这些是假设数字，只用于说明计算方法。

#### 草稿长度、模型与负载如何影响收益

**草稿长度决定一轮最多能推进多远**。 增加长度也会增加起草和验证成本，而且后面的候选只有在前面全部接受时才能使用。如果经常在第二个位置就拒绝，继续起草到第八个位置的价值就很有限。

**草稿模型决定起草成本与接受表现**。 更强的草稿可能连续猜中更多 token，但自身也可能更慢、占用更多显存。选择时需要比较整轮成本与有效输出数量，而不能只看接受率。 Trade off

实际负载决定还有多少加速空间。 第 2 节讨论过低并发下利用空闲计算能力的机会；此外，长上下文会增加 Attention 读取历史 KV 的成本，草稿权重和额外缓存也会影响可支持的并发量。因此，单请求的 Decode 加速比不能直接当作服务吞吐的提升比例。

评估时应固定目标模型、硬件、输入数据、采样参数及输出长度限制，同时观察每轮提交数、整轮耗时、Decode 延迟与服务吞吐。若请求的大部分时间花在 Prefill 上，即使 Decode 明显变快，端到端收益仍可能有限。

理解这些概念后，可以继续阅读[第十章代码走读](https://github.com/Hayden727/zero-to-sglang/blob/e0a27e53cd602325b8bee66598929f63a04499aa/course-material/ch/part2/%E7%AC%AC10%E7%AB%A0_%E6%8A%95%E6%9C%BA%E8%A7%A3%E7%A0%81_%E4%BB%A3%E7%A0%81.md)，进一步看验证位置如何对齐、候选如何传给目标模型，以及接受结果如何影响缓存。本章聚焦独立草稿与线性候选，候选树和其他草稿机制不在此展开。
