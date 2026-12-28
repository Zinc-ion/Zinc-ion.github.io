---
title: "GPU 推理引擎 Code Review 防坑清单：从四类真实审查缺陷提炼的工程守则"
date: 2026-12-28
summary: "结合 vLLM 投机解码短词表与 SM89 算子适配的真实代码审计复盘，逐一拆解外部输入强转吞错、量化对齐与全负 logits 尾行越界、隐式全局引用导致的显存泄漏、双输入张量不对称地址校验，以及防止算子静默回退的单元测试模式。"
tags:
  - "Code Review"
  - "vLLM"
  - "GPU"
  - "显存泄漏"
  - "内存对齐"
  - "单元测试"
featured: false
order: 4
---

# GPU 推理引擎 Code Review 防坑清单：从四类真实审查缺陷提炼的工程守则

> **核心复盘**：在 GPU 推理引擎里，最危险的缺陷往往不会在“标准 2 的幂次测试集”上直接报错。它们更常以**静默类型截断、隐蔽显存滞留、非对齐边缘尺寸越界、以及悄然回退到慢速算子**的形式穿过常规 CI，直到换上冷门词表维度、异常输入视图或长稳压测时才暴露。

在做 **vLLM 原生 MTP 投机解码短词表优化** 与 **SM89 Skinny GEMM 算子适配** 的完整代码审计过程中，我集中复盘了四类极具代表性的真实缺陷，以及配套的防退化测试策略。下面逐一给出**问题写法 vs 修正写法**对照，并把每类问题沉淀成可直接用于日常 Code Review 的排查守则。

![GPU 推理引擎 Code Review 四类隐蔽缺陷与防静默回退排查决策图谱](/images/gpu-inference-code-review-checklist/review-bug-taxonomy.svg)

---

## 一、外部输入先强转、后校验 + 按长度短路吞掉重排

在给投机解码加载自定义短词表索引（例如 JSON 列表或 `.npy` 数组，对应 `eagle/utils.py` 一类的配置与索引加载逻辑）时，下面这种写法看似干净，实则同时埋了三颗雷：

```python
# 问题写法：先强转再说，且仅凭长度决定是否短路
raw = json.loads(path.read_text())
if not isinstance(raw, list):
    raise ValueError("shortlist must be a JSON list")
ids = torch.tensor(raw, dtype=torch.int64)                      # 隐患 1：静默强转

arr = np.load(path)
ids = torch.from_numpy(arr).to(dtype=torch.int64)               # 隐患 1：同样直接强转

if ids.numel() >= target_vocab_size:                            # 隐患 2：只看长度，不管顺序
    return None
```

修正后的防御式加载路径需要把**原始类型校验**放在所有强转之前，把**恒等顺序校验**放进短路条件，并补齐维度、范围与去重不变量：

```python
# 修正写法：强转前校验原始类型，短路前验证恒等映射，并检查范围与唯一性
raw = json.loads(path.read_text())
if not isinstance(raw, list) or not all(
    isinstance(x, int) and not isinstance(x, bool) for x in raw
):
    raise ValueError("shortlist JSON must be a flat list of integer token IDs")
ids = torch.tensor(raw, dtype=torch.int64)

arr = np.load(path)
if not isinstance(arr, np.ndarray) or not np.issubdtype(arr.dtype, np.integer):
    raise ValueError("shortlist .npy must contain an integer ndarray")
ids = torch.from_numpy(arr).to(dtype=torch.int64)

if ids.ndim != 1 or ids.numel() == 0:
    raise ValueError("shortlist must be a non-empty 1D tensor")
if int(ids.min().item()) < 0 or int(ids.max().item()) >= target_vocab_size:
    raise ValueError("shortlist token IDs out of [0, target_vocab_size) range")
if torch.unique(ids).numel() != ids.numel():
    raise ValueError("shortlist must not contain duplicate token IDs")

# 仅当长度相等且严格等于 [0, 1, ..., V-1] 恒等序列时，才允许短路跳过重映射
if ids.numel() == target_vocab_size and torch.equal(
    ids, torch.arange(target_vocab_size, dtype=torch.int64)
):
    return None
```

这段不到 20 行的改动，堵死了三个极易被忽略的失效路径：

1. **浮点静默截断**：若配置文件误写入 `[1.0, 2.5, 3.0]`，直接调用 `torch.tensor(..., dtype=torch.int64)` 或 `.to(torch.int64)` 不会抛异常，而是悄无声息截断成 `[1, 2, 3]`，导致整份词表映射错位；
2. **Python 布尔继承陷阱**：在 Python 中 `bool` 是 `int` 的子类，**`isinstance(True, int)` 返回 `True`**。若 JSON 中混入 `[True, False, 2]`，普通的 `isinstance(x, int)` 检查会直接放行并转成合法 token ID `[1, 0, 2]`。因此必须显式附加 `not isinstance(x, bool)`；而在 NumPy 侧，`np.bool_` 不属于 `np.integer` 子类，`np.issubdtype(arr.dtype, np.integer)` 天然能同时拦住浮点与布尔数组；
3. **长度短路吞掉全词表重排**：如果用户传入的是全词表重排序列（例如 4 词表传 `[3, 2, 1, 0]`），`ids.numel() >= target_vocab_size` 会误判为“全集无需处理”并直接返回 `None`，彻底吞掉重排语义；同时还必须一并封堵负数、越界上界与重复 ID（否则后续 `index_copy_` 会发生同一列覆盖写冲突）。

::: tip 审查口诀 #1
- 凡看到**外部输入紧跟 `.to(int64)` 或类型强转**，立刻追问：“原始对象里混入 `float` 或 `bool` 会报错还是静默截断？”
- 凡看到**用 `len == N` 当作无需操作的短路分支**，立刻追问：“长度等于 `N` 但顺序打乱了怎么办？”
:::

---

## 二、物理对齐行数（Padded）与逻辑词表（Org）混写引发的全负 logits 越界

在把 Target 的 `lm_head` 切片并量化为紧凑的 Draft 投影头时，常规实验往往习惯选取 `65536` 或 `131072` 这类 2 的幂次作为词表大小——它们恰好同时满足所有硬件对齐倍数，完美掩盖了物理对齐与逻辑维度的错配：

```python
# 问题写法：直接沿用 target 的 padding_size，且把物理/逻辑词表写成同一个数
compact = ParallelLMHead(
    v_draft,
    target_lm_head.embedding_dim,
    padding_size=target_lm_head.padding_size,       # 隐患 1：未合并量化内核对齐约束
)
compact.weight.data[:v_draft].copy_(
    target_lm_head.weight.data.index_select(0, shortlist_gpu)
)
...
lp.vocab_size = v_draft                             # 隐患 2：物理行数被写成逻辑大小
lp.org_vocab_size = v_draft
```

修正写法把**约束合并**、**尾行清零**与**双字段分离绑定**全部落到明处：

```python
# 修正写法：用最小公倍数合并对齐约束，尾行清零，并严格区分物理行数与逻辑词表
padding_size = target_lm_head.padding_size
if quantization is not None:
    padding_size = math.lcm(padding_size, lm_head_padding_size(1))

compact = ParallelLMHead(
    v_draft,
    target_lm_head.embedding_dim,
    padding_size=padding_size,
)
compact.weight.data[:v_draft].copy_(
    target_lm_head.weight.data.index_select(0, shortlist_gpu)
)
if compact.weight.shape[0] > v_draft:
    compact.weight.data[v_draft:].zero_()
...
# 物理行数（padded）与逻辑有效词表（org）严格配对赋值
lp.vocab_size = head.num_embeddings_padded          # 例如 4099 对齐后为 4160
lp.org_vocab_size = v_draft                         # 逻辑真实词表保持 4099
```

把一个非对齐质数 **`v_draft = 4099`**（且设 `target_lm_head.padding_size = 1`）代入旧代码走一遍，两层灾难会接连爆发：

1. **量化内核对齐崩溃**：W4A16 NVFP4（Marlin）等量化内核对权重输出维度有 64 行硬对齐要求。如果盲目沿用 Target 未对齐时的 `padding_size = 1`，量化打包或内核启动阶段就会直接报错；用 `math.lcm(target_padding, quant_padding)` 才能同时满足原头布局与量化内核两套约束，把 `4099` 补齐至物理 `4160` 行；
2. **全负 logits 下的零权重假词越界**：为了不引入垃圾数值，物理补齐多出来的 61 个尾行（下标 `4099..4159`）权重会被清零。但清零本身**并不安全**——隐状态向量 $h$ 与零权重尾行的点积恒等于 $h \cdot \mathbf{0} = 0.0$。一旦旧代码把 `lp.vocab_size` 误写成 `4099`，`LogitsProcessor` 发现 `vocab_size == org_vocab_size` 便跳过尾行裁剪，直接把 `[B, 4160]` 交给采样器。只要某解码步 4099 个真实词的 logits **碰巧全为负数**（比如最优真实词是 `-0.5`），61 个假词的 `0.0 > -0.5` 立刻胜出，`argmax` 返回落在 `[4099, 4160)` 的越界下标，直接触发后续查表崩溃或非法 token 污染。

将 `lp.vocab_size` 绑定为 `head.num_embeddings_padded`（`4160`）、`lp.org_vocab_size` 绑定为 `v_draft`（`4099`）后，`LogitsProcessor` 在 GEMM 完成后会自动截断保留前 `4099` 列，从根源消灭零尾行胜出风险。

::: tip 审查口诀 #2
2 的幂次（`4096`、`65536`、`131072`）永远测不出对齐 Bug。审查时只要看到**成对出现的物理/逻辑维度字段**（如 `vocab_size` 与 `org_vocab_size`、`padded_size` 与 `logical_size`）或硬件对齐逻辑，立刻拿 **“非对齐质数（如 `4099`）+ 全负 logits 输入”** 做脑内推演并写入单测。
:::

---

## 三、临时大张量传入带全局缓存的库函数导致显存泄漏（+ 热换权与 TP 安全闸门）

显存占用异常往往比功能崩溃更难察觉：服务能正常启动、精度完全无误，但莫名多吃了半个 GB 显存，压榨了宝贵的 KV Cache 预算。下面是一处极其隐蔽的真实显存泄漏案例：

```python
# 问题写法：直接调用公开量化拷贝 API，随后 del 临时权重以为能释放显存
if quantization is not None:
    head = quantized_lm_head_copy(compact, quantization)
    del compact                     # 实际无法回收！~0.50 GiB BF16 切片永久滞留显存
```

表面看，`compact` 只是函数内创建的临时 BF16 `ParallelLMHead`（按 `131072 × 2048 × 2 B` 计算，体积约 **`0.50 GiB`**），量化完成后立刻 `del compact` 似乎天经地义。但点进上游 `quantized_lm_head_copy` 实现会发现，框架为了支持后续在线热重载（direct reload），顺手把传入的原始 BF16 对象登记进了一个全局字典 `online.lm_head._SOURCES` 并持有强引用。

只要量化后的 `head` 仍在模型中存活，全局字典就会把 `compact` 死死钉在显存里，Python 引用计数永远无法归零。修正后改走跳过全局注册的底层量化接口，显式重置元信息后再释放：

```python
# 修正写法：调用底层 _quantize_copy 跳过全局 _SOURCES 注册，立刻释放临时 BF16 权重
if quantization is not None:
    head = _quantize_copy(compact, quantization)
    get_layerwise_info(head).reset()
    del compact
    torch.accelerator.empty_cache()
```

实测数据验证了这笔账：在 `128K` 短词表 + `K=6` 配置下，修复前模型静态显存占用为 **`36.96 GiB`**，绕过全局强引用注册后立即回落至 **`36.46 GiB`**，净释放整整 **`0.50 GiB`**（相比上游全词表 NVFP4 的 `36.58 GiB`，短词表终于兑现了 `0.12 GiB` 的净显存节余，而不是反增）。

### 配套的 Fail-Fast 工程安全闸门

绕开框架托管的全局注册表并不是“改完就收工”，工程上必须同步封闭两条关联边界，遵循 **Fail-Fast（显式拒绝而非静默失步）** 原则：

1. **热重载入口拒绝在线 direct reload（`reload/direct.py`）**：
   派生出的短词表 Draft `lm_head` 已经是通过拷贝、切片与独立量化生成的副本，且不再挂载于 `_SOURCES`。如果运行期触发原地热换权，直接覆盖 Target 权重并不会自动重新切片和量化 Draft，导致 Target 与 Draft 权重版本彻底分裂、接受率断崖下跌。因此必须在 direct reload 校验入口显式拦截：

   ```python
   if spec is not None and (
       spec.draft_lm_head_quantization is not None
       or spec.draft_vocab_size is not None
       or spec.draft_vocab_shortlist_path is not None
   ):
       return "draft_lm_head_quantization/shortlist"
   ```

2. **多卡张量并行（`TP > 1`）入口显式拒绝**：
   单卡（`TP = 1`）时，Target 完整的 `248K` 词表权重位于同一张卡，可直接用全局 `shortlist_gpu` 执行 `index_select`。但在 `TP > 1` 下，`ParallelLMHead` 已按词表维将权重切分到多张卡，每张卡只持有局部词表区间，绝不能拿全局 ID 直接索引。在未实现跨卡分片重映射之前，必须在入口第一行明确拦截：

   ```python
   if target_lm_head.tp_size != 1:
       raise NotImplementedError(
           "draft_vocab_size shortlist currently supports tensor_parallel_size=1."
       )
   ```

::: tip 审查口诀 #3
- 看到函数内部**构造大尺寸临时 GPU 张量/模块 → 传给高层库函数 → 紧接着 `del`**，务必跳转进库函数内部核查是否存在全局 `dict`、注册表、LRU 缓存或模块 Hook 持有了强引用。
- 每当你**主动绕过某项框架托管机制**（如缓存注册、分布式封装），立刻列出所有依赖该机制的下游入口（热重载、checkpoint 导出、`TP > 1`），逐一补齐 Fail-Fast 报错。
:::

---

## 四、双输入 GPU 算子的不对称对齐校验与静态缓冲复用边界

当代码下沉到自定义 GPU 内核（如 CuTe-DSL Skinny GEMM）与 CUDA Graph 采样热路径时，两类契约漏洞最容易引发难以复现的线上故障：**指针硬件对齐前提校验不对称**，以及**静态复用缓冲的隐式不变量未被显式保护**。

### 1. 双输入算子的不对称指针校验：`contiguous` 不等于 16-byte 对齐

在 `skinny_gemm.py` 与 `low_latency_gemm.py` 的运行时路由检查中，曾出现过非常典型的“查了左操作数、漏了右操作数”的不对称校验：

```python
# 问题写法：只检查了激活 A 的行步长与首地址对齐，权重 B 只检查了是否连续
# skinny_gemm.py
if not row_stride_ok(a, config):
    raise ValueError("a must be row-major with vector_width-aligned rows")
# 遗漏了对 b.data_ptr() 的向量宽对齐检查

# low_latency_gemm.py (_runtime_ok)
ok = (
    ...
    and row_stride_ok(x, config)
    and _is_packed_row_major(weight)   # 仅保证 is_contiguous()，不保证首地址 16B 对齐！
)
```

修正方式是对称补齐权重张量的首地址与行步长对齐断言：

```python
# 修正写法：对输入 A 与权重 B 实施完全对称的对齐前提校验
# skinny_gemm.py
if not row_stride_ok(a, config):
    raise ValueError("a must be row-major with vector_width-aligned rows")
if b.data_ptr() % (config.vector_width * b.element_size()) != 0:
    raise ValueError("b must be vector_width-aligned")

# low_latency_gemm.py (_runtime_ok)
ok = (
    ...
    and row_stride_ok(x, config)
    and _is_packed_row_major(weight)
    and row_stride_ok(weight, config)
)
```

这里潜伏着一个极容易骗过 PyTorch 开发者的误区：**`tensor.is_contiguous() == True` 绝不保证 `tensor.data_ptr()` 满足 16 字节向量化对齐**。

构造一个最简反例即可现形：

```python
backing = torch.empty(n * k + 1, dtype=torch.bfloat16, device="cuda")
weight = backing[1:].view(n, k)   # is_contiguous() == True，stride == (k, 1)
assert weight.data_ptr() % 16 == 2  # 首地址仅按 2 字节对齐！
```

Skinny GEMM 为了打满显存总线，单线程按 `vector_width = 8` 发射 128-bit（8 × 2 B = 16 字节）向量加载指令。一旦首地址仅按 2 字节对齐却通过了 `_is_packed_row_major` 检查进入内核，GPU 侧会直接触发硬件地址未对齐异常（`misaligned address`）。

审查这类代码最有效的方法是 **双输入对称性扫描法**：凡涉及 `matmul(A, B)`、Attention `Q/K/V` 或量化权重/Scale 多输入算子，只要看到代码为 `A` 检查了某项硬件约束（`device`、`dtype`、`is_contiguous`、`stride`、`data_ptr() % align`），立刻逐条横向对照 `B` 与输出张量 `out` 是否做了完全等价的检查。

### 2. CUDA Graph 静态缓冲复用的安全不变量

再看 `speculator.py` 采样热路径中的一处性能优化。当投机解码开启概率采样（`temperature > 0`）时，下游拒绝采样需要完整的 248K 词表分布 $q$ 来与 Target 分布 $p$ 计算残差 $\max(0, p - q)$。为了兼容 CUDA Graph 静态显存地址要求，启动阶段预先分配了一张全填 `-inf` 的完整词表缓冲：

```python
# 启动阶段预分配静态缓冲（仅初始化填一次 -inf）
self._draft_scatter_buf = torch.full(
    (self.max_num_reqs, self.vocab_size),
    float("-inf"),
    dtype=dtype,
    device=self.device,
)

# 每步采样热路径：直接原地覆写选中列，刻意省略 buf.fill_(-inf)
if self._draft_shortlist_ids is not None:
    buf = self._draft_scatter_buf[: logits.shape[0]]
    buf.index_copy_(1, self._draft_shortlist_ids, logits.to(buf.dtype))
    logits = buf
```

这段代码省略了每步全词表的 `buf.fill_(-inf)`，省下一笔可观的显存写带宽。它在当前设计中**完全安全**，但仅依赖于两条严格的隐式不变量：

- **不变量 1（固定写入列集）**：`self._draft_shortlist_ids` 在整个服务生命周期内恒定不变。每步解码覆写的永远是完全相同的列集合，被裁掉的表外列自初始化起从未被写入，始终维持 `-inf`，经 softmax 后概率严格为 `0.0`，下游拒绝采样即可 100% 依靠残差分布恢复表外词；
- **不变量 2（下游零原地改写）**：消费 `logits` 的下游算子不得对 `buf` 执行原地修改（in-place mutation），尤其不能污染表外列。

反过来，一旦未来演进中打破任一条件——例如升级为**动态短词表**（不同步或不同请求切换候选列集合，导致上一轮写入的列未清空而残留成“幽灵高分词”），或者下游新增了原地 logit 惩罚算子——这三行就会立刻变成极其隐蔽的跨步数据污染 Bug。因此在 Review 任何“免清空静态缓冲”优化时，都应要求在代码注释与图重放单测中显式锚定这两条不变量。

---

## 五、测试守则：防“静默回退”的单元测试与可落地 Review 检查表

### 1. 警惕性能优化中的“伪绿灯测试”与 `monkeypatch` 回退埋雷法

高性能算子接入推理引擎后，最常见的测试盲区不是“算错了”，而是 **“以为走了优化核，实际悄悄回退到了通用慢速路径”**。

举一个真实场景：当投机步数从 `K = 3` 扩到 `K = 6` 时，Target 验证批大小从 `M = 4` 变为 `M = 7`。如果 SM89 调优表漏配了 `M = 7`，或者路由条件里某项对齐检查写反，运行时就会静默回退到 `torch.nn.functional.linear`（cuBLAS）。因为回退路径算出的数值与 FP32 参考结果完全一致，常规的 `torch.testing.assert_close` 单测会 **100% 绿灯通过**，把失效优化直接放进主干。

根治“伪绿灯”的标准写法是**回退埋雷法**——在调用目标算子前，先断言运行时条件满足，再用 `monkeypatch` 把回退入口直接替换成 `pytest.fail`：

```python
def test_sm89_skinny_gemm_no_silent_fallback(monkeypatch):
    # 构造目标形状与对齐张量，首先断言前置路由条件为真
    assert low_latency_gemm._runtime_ok(x, weight, config)

    # 给回退路径 F.linear 埋雷：一旦静默回退，测试当场失败
    monkeypatch.setattr(
        torch.nn.functional,
        "linear",
        lambda *args, **kwargs: pytest.fail("unexpected F.linear fallback"),
    )

    output = low_latency_gemm._qwen4_exp_low_latency_gemm(x, weight)
    ref = (x.float() @ weight.float().t()).to(output.dtype)
    torch.testing.assert_close(output, ref, rtol=1e-2, atol=1e-2)
```

只有把“**必走目标路径**”与“**数值精度一致**”同时作为断言门禁，性能优化单测才真正具有回归防护力。

### 2. 推荐同步落地的三类专项单测

在推理引擎改动合入前，建议将以下三类测试作为固定标配：

1. **回退埋雷 + 负向拒入双轨测试**：正例用 `monkeypatch` 锁死 `F.linear` 验证每个新注册的 `(M, N, K)` 均命中优化核；反例故意构造偏移视图 `backing[1:].view(n, k)`，断言 `_runtime_ok` 返回 `False` 并安全回退或抛出明确 `ValueError`，防止硬件崩溃；
2. **非对齐质数维度 + 全负 logits 边界测试**：以 `v_draft = 4099`、`target.padding_size = 1` 构建量化短词表头，构造全负输入 logits，验证物理 `4160` 尾行被正确裁剪、输出形状严格为 `[B, 4099]` 且绝不选中零权重假词；
3. **CUDA Graph 捕获/重放多步闭环测试**：不要只停留在 Eager 单测。对图内热路径（包括贪心 `index_select` 与概率分支 `sample_draft → DraftLogitsCache → rejection_sample`）在真实 CUDA Graph 捕获后连续重放多步、喂入不同输入，验证无动态显存申请、无隐式主机同步、静态缓冲不跨步污染，且概率分支可正确恢复表外词。

### 3. GPU 推理引擎 Code Review 快速检查表

| 缺陷类别 | 审查触发信号（看见什么停下来） | 潜伏失效机制 | 10 秒核查动作与防线 | 必配回归单测 |
| :--- | :--- | :--- | :--- | :--- |
| **外部输入强转与短路** | 文件加载直连 `.to(int64)`；按 `len >= V` 短路返回 `None` | `float` 静默截断；Python `bool` 是 `int` 混入合法 ID；全词表重排被吞 | 强转前验原始类型（`int` 且非 `bool` / `np.integer`）；短路必验 `equal(arange)` + 范围/去重 | `float`/`bool`/倒序重排/负数/重复 ID 负例测试 |
| **硬件对齐与尾行越界** | 成对 `vocab` / `org_vocab` 字段；量化头沿用原 `padding_size` | 非 64 倍数维度触发内核崩溃；未裁尾行时全负 logits 让零权重假词 `0.0` 胜出 | `math.lcm` 合并对齐并清零尾行；物理 `padded` 与逻辑 `org` 严格分赋 | 质数维度（如 `4099`）+ 全负 logits 边界测试 |
| **全局缓存泄漏与状态失步** | 临时大张量传高层库函数后 `del`；派生头跳过托管或忽略 `TP > 1` | 库函数写入全局 `_SOURCES` 等字典形成强引用，大显存无法释放；热载导致权重分裂 | 追查库函数全局字典/Hook；跳过注册后同步在 `reload` 与 `TP > 1` 加 Fail-Fast 闸门 | 显存前后对比验证 + 热载拒绝 / `TP > 1` 异常断言 |
| **双输入对齐与静态复用** | 多输入核仅验 `A` 不验 `B`；`is_contiguous` 当对齐；免 `fill_` 复用缓冲 | 偏移视图连续但首地址未 16B 对齐触发硬件异常；动态列集或原地改写导致跨步脏读 | 双输入对称扫描 `data_ptr` 与 `stride`；显式声明静态缓冲“固定列集 + 下游只读”双不变量 | 偏移 1 元素视图拒入核测试 + CUDA Graph 多步重放 |
| **优化路径静默回退** | 性能 PR 单测只比对输出误差；新增步数/形状（如 `M=7`）未验证命中 | 路由漏配或前置条件误判时静默回退 `F.linear`，数值全对呈“伪绿灯” | `monkeypatch` 锁死 fallback 直接 `pytest.fail`；结合 Formal Trace 核对目标核调用次数 | 全形状表回退埋雷单测 + Trace 核调用计数核验 |

---

## 延伸阅读

- [PyTorch CUDA Graph 与 Triton / CuTe-DSL Skinny GEMM 实战](/notes/inference/pytorch-cuda-graph-triton-skinny-gemm)
- [LLM 推理 Profiling 与基准测试统计学防坑指南](/notes/profiling/llm-profiling-benchmark-statistics)
- [Qwen4-35B-A3B-FP8 原生 MTP 投机解码单卡推理优化（vLLM PR #73269）](/projects/qwen4-mtp-vllm-sm89)
