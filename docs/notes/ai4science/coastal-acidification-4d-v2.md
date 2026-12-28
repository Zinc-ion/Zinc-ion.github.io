---
title: "全球近岸海域酸化 4D 重构：数据质量排障与 v2 集成建模"
date: 2026-05-13
summary: "整理全球近岸海域酸化 4D 数据重构项目中的关键工程排查（GLORYS12 读取校验、CODAP 观测验证下 AT/CT/pH 偏差根因定位）与 v2 特征增强及多算法集成对比。"
tags:
  - "AI4Science"
  - "海洋酸化"
  - "4D重构"
  - "特征工程"
featured: false
order: 2
---
# 全球近岸海域酸化 4D 重构：数据质量排障与 v2 集成建模

> 本篇从项目研发日志中精选提炼出数据质量排障闭环与 v2 集成建模核心结果。

## Step 04 与 Step 06 中 GLORYS12 时间索引读取排障

在排查 GLORYS12 再分析数据按月对齐时，发现一个隐蔽但影响显著的读取 Bug：脚本逻辑是**先把 GLORYS 的 `time` 变量转为日期，再按最近日期匹配目标月份索引**。

原先 Step 04 和 Step 06 中误写为按“天”偏移：

```R
g_dates <- as.Date("1950-01-01") + g_time
```

但 GLORYS12 NetCDF 文件中 `time` 的实际单位是：

```Plain Text
hours since 1950-01-01
```

若按“天”而非“小时”解析：

- `1993-01` 原本对应第 1 个时间步，`1993-07` 对应第 7 个时间步；
- 错误写法会把 `g_time` 解析到 2982 年之后；
- 导致 `which.min(abs(g_dates - target_date))` 几乎总是错误落回**当年第 1 个时间步**。

在 1993 年数据上复现验证后，将解析逻辑修正为按小时换算。


---

## CODAP 外部验证排查：AT 正常、CT 重建偏大、pH 重建偏小


![图 1](/images/coastal-acidification-4d-v2/img-1.png)


![图 2](/images/coastal-acidification-4d-v2/img-2.png)


![图 3](/images/coastal-acidification-4d-v2/img-3.png)


### 问题根因分析

排除 `CODAP` 数据文件本身与 `06b` 验证脚本的逻辑问题后，残留的“**`AT` 基本正常、`CT` 系统偏大、`pH` 系统偏小**”定位为主流程中的**特征源错配**：

- 训练阶段使用了 `GLODAP` 实测数据中的 `AOU` 作为输入特征；
- 全球重建阶段却传入 `WOA` 气候态场，且本地最初缺失 `WOA23_AOU_month*.nc`，导致旧版 Step 6 实际回退使用了 `WOA oxygen` 来替代 `AOU`。

从特征重要性结果（`shap_importance_CT.csv`）来看，`AOU` 恰恰是 `CT` 模型的首要特征，因此特征错配直接拉偏了 `CT` 预测；而 `pH` 由 `AT + CT` 经 `PyCO2SYS` 推导得到，`CT` 偏高便连锁导致 `pH` 偏低，与 CODAP 外部验证的方向完全一致。

### 链路修复措施

将全链路特征口径统一为 `woa_AOU`：

- **Step 2**（`modules/02_download_reanalysis.R`）：默认补齐 `WOA23 AOU` 数据下载；
- **Step 4**（`modules/04_preprocess_align.R`）：训练特征统一改用 `woa_AOU`；
- **Step 6**（`modules/06_reconstruct_4D.R`）：重建阶段统一读取 `woa_AOU`，彻底移除回退到 `oxygen` 的逻辑。

由此需要按顺序重跑以下四个步骤（同时需要注意：由于 internal CV 是在 `GLODAP` 内部做分折，而 `CODAP` 属于独立外部站点观测且为“月均格点 vs 实测点”近邻比对，消除 `AOU` 错配后才能准确度量剩余模型误差）：

1. 补下载 `WOA AOU`

```Bash
cd <DATA_DIR>/Sea_4D_Data

tmux new-window -n "woa_aou" \
"cd <DATA_DIR>/Sea_4D_Data && \
 Rscript -e \"source('modules/02_download_reanalysis.R'); download_woa2023(variables = c('AOU'), resolution = '01')\" \
 2>&1 | tee step02_woa_aou.log; \
 echo; echo '[DONE] woa_aou'; exec bash"
```

2. 重建训练集（Step 04）

```Bash
tmux new-window -n "step04" \
"cd <DATA_DIR>/Sea_4D_Data && \
 Rscript modules/04_preprocess_align.R \
 2>&1 | tee step04.log; \
 echo; echo '[DONE] step04'; exec bash"
```

3. 重新训练模型（Step 05）

```Bash
tmux new-window -n "step05" \
"cd <DATA_DIR>/Sea_4D_Data && \
 Rscript modules/05_xgboost_model.R \
 2>&1 | tee step05.log; \
 echo; echo '[DONE] step05'; exec bash"
```

4. 重新执行 Step 06 重建与 `validate_against_codap()` 外部验证。

## 修复后重跑策略

并行方案沿用 **8 个 `tmux` 窗口 + 8 个单线程 `R` 进程**。为便于单独对照 `AOU` 替换前后的收益，将新输出写入独立目录 `2-output/reconstruct_aou_test/`，避免覆盖旧结果；同时直接调用 `modules/06_reconstruct_4D.R` 分段重建，避免 `main_pipeline_v2.R` 在多窗口并行时重复触发验证互相覆盖。


---

## 将 `woa-oxygen` 换成 `woa-aou` 后，指标提升但 CT 和 pH 偏移仍未消除


![图 4](/images/coastal-acidification-4d-v2/img-4.png)


![图 5](/images/coastal-acidification-4d-v2/img-5.png)


![图 6](/images/coastal-acidification-4d-v2/img-6.png)


### 训练-推理特征一致性思考：为何不能混用船测 AOU 与气候态 AOU

将重建输入由 `woa-oxygen` 替换为 `woa-AOU` 后，验证指标有所改善，但 `CT` 和 `pH` 的系统性偏移仍未完全消除。核心问题在于**训练目标与输入协变量的分布一致性**：

- **目标变量 $y$**：使用 `GLODAP` 真实船测的 `AT / CT` 作为监督标签完全合理，模型本就应学习真实的碳酸盐观测值；
- **输入特征 $X$**：全球 4D 格点重建阶段并不存在逐格点、逐月的船测 `AOU`。若训练时喂给模型“真实船测 AOU”，推理时却换成“WOA 气候态 AOU”，便引入了典型的 **Train-Inference Distribution Shift（训练-推理特征不一致）**：

```Plain Text
训练时：X = 真实船测 AOU
推理时：X = 气候态 AOU 替代值
```

由于 `AOU` 是 `CT` 模型的首要特征，这种分布偏移会直接放大系统偏差。因此建模策略必须与任务目标对齐：

- 若任务仅限“解释 GLODAP 站点观测”，可使用船测 `AOU`；
- 若任务为“全球 4D 格点重建”，训练阶段应统一采用重建阶段同样可获取的协变量（如 `WOA AOU` / 动态构造的 `AOU_dynamic`、GLORYS 温盐、MLD、大气 $\text{CO}_2$）。

需要辩证看待“气候态协变量是否属于失真数据”：`WOA AOU` 并非拟合标签，而是**可用协变量**——它虽然比船测数据更平滑、缺少部分年际扰动，但保证了训练与重建输入空间的一致性。在数据驱动重建任务中，**分布一致但略带平滑噪声的特征，往往比“训练用真值、推理用替代值”更稳健**。这也是后续在 v2 中进一步引入 `AOU_dynamic`（由实时 GLORYS12 温盐计算氧饱和度并与气候态氧结合）的直接动机。

---

## 全球近岸海域酸化 4D 重构 — v2 模型训练报告

**运行日期**：2026-05-09 | **服务器**：aarch64 (Rocky Linux 9.7) | **R 版本**：4.5.3

---

### 特征增强 (Step 5b)

#### 1.1 训练集概览

| 指标 | 数值 |
| --- | --- |
| 总样本数 | 4,436 |
| K-Fold 训练集 | 3,793 |
| K-Fold 验证集 | 643 |
| 特征数量 | 13 |

#### 1.2 特征统计

| 特征 | 均值 | 标准差 | 范围 |
| --- | --- | --- | --- |
| `glorys_temp` (°C) | 10.03 | 8.45 | [-2.12, 31.38] |
| `glorys_sal` (PSU) | 33.71 | 1.87 | [16.02, 37.09] |
| `AOU_dynamic` (μmol/kg) | 31.20 | 46.33 | [-61.16, 261.54] |
| `woa_NO3` (μmol/kg) | 8.34 | 7.70 | [0, 39.65] |
| `AT` (μmol/kg) | 2,264.72 | 70.55 | [1,894.5, 2,422.9] |
| `CT` (μmol/kg) | 2,105.31 | 86.49 | [1,834.9, 2,348.3] |
| `pH_insitu` | 7.98 | 0.18 | [7.38, 8.38] |


#### 1.3 动态 AOU 诊断

- **AOU_dynamic 覆盖率**：80.9%
- **与旧 WOA AOU 相关系数**：$r = 0.9644$
- **均值差**：-1.74 μmol/kg（差异微小，一致性高）

#### 1.4 新增特征

- **AOU_dynamic**：使用 GLORYS12 实时温盐计算 O₂ 饱和浓度，扣除 WOA2023 O₂ 气候态
- **nAT / nCT**：盐度归一化总碱度与溶解无机碳（$nAT = AT \times 35 / S$, $nCT = CT \times 35 / S$）

---

### 多算法集成训练 (Step 5c)

#### 2.1 方法

- **模型**：XGBoost (3.2.1.1)、LightGBM (4.6.0)、Random Forest / ranger (0.18.0)
- **验证策略**：10-fold cruise-stratified cross-validation（fold 1 作为 hold-out）
- **集成方式**：验证集 $R^2$ 加权平均
- **训练分层**：surface ($\le 200$ m) / subsurface ($> 200$ m)
- **特征集**：7 组（AT_surface, AT_subsurface, CT_surface, CT_subsurface, pH_direct, nAT_surface, nCT_surface）

#### 2.2 主指标结果（验证集，hold-out fold）

| 特征集 | 目标 | 层 | `n_val` | 最佳单模型 | 单模型 $R^2$ | 集成 $R^2$ | 集成 RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `AT_surface` | AT | 0–200 m | 488 | ranger | 0.797 | 0.760 | 24.76 |
| `AT_subsurface` | AT | >200 m | 40 | lightgbm | 0.390 | 0.423 | 16.92 |
| `CT_surface` | CT | 0–200 m | 488 | ranger | 0.727 | 0.735 | 30.95 |
| `CT_subsurface` | CT | >200 m | 40 | lightgbm | 0.894 | 0.879 | 17.64 |
| `pH_direct` | pH | all | 528 | ranger | 0.765 | 0.773 | 0.045 |
| `nAT_surface` | nAT | 0–200 m | 488 | ranger | 0.577 | 0.560 | 31.66 |
| `nCT_surface` | nCT | 0–200 m | 488 | ranger | 0.646 | 0.649 | 40.26 |

> **注**：subsurface 层仅 40 个验证样本，指标波动较大，仅作参考。

#### 2.3 各模型详细对比

##### AT_surface（表层总碱度）— 核心指标

| 模型 | RMSE | MAE | Bias | $R^2$ |
| --- | --- | --- | --- | --- |
| ranger | 22.77 | 14.93 | 11.35 | 0.797 |
| lightgbm | 25.97 | 17.16 | 10.56 | 0.736 |
| xgboost | 26.89 | 18.15 | 13.16 | 0.717 |
| ensemble | 24.76 | 16.19 | 11.67 | 0.760 |

##### pH_direct（直接 pH 反演）— 核心创新

| 模型 | RMSE | MAE | Bias | $R^2$ |
| --- | --- | --- | --- | --- |
| ranger | 0.0453 | 0.0297 | -0.0009 | 0.765 |
| lightgbm | 0.0469 | 0.0325 | -0.0047 | 0.749 |
| xgboost | 0.0489 | 0.0335 | -0.0176 | 0.727 |
| ensemble | 0.0445 | 0.0292 | -0.0076 | 0.773 |

##### CT_surface（表层溶解无机碳）

| 模型 | RMSE | MAE | Bias | $R^2$ |
| --- | --- | --- | --- | --- |
| ranger | 31.40 | 21.27 | 14.26 | 0.727 |
| lightgbm | 32.64 | 23.64 | 3.47 | 0.705 |
| xgboost | 32.79 | 22.25 | 7.70 | 0.702 |
| ensemble | 30.95 | 20.23 | 8.54 | 0.735 |

#### 2.4 模型贡献权重

| 特征集 | XGBoost | LightGBM | Ranger |
| --- | --- | --- | --- |
| `AT_surface` | 31.90% | 32.70% | 35.40% |
| `CT_surface` | 32.90% | 33.00% | 34.10% |
| `pH_direct` | 32.40% | 33.40% | 34.10% |
| `nAT_surface` | 33.60% | 30.00% | 36.40% |
| `nCT_surface` | 32.50% | 33.60% | 33.90% |

> Ranger 在所有 7 个特征集中均贡献最高或次高权重。

---

### 与 v1 基线对比

| 目标 | v1 基线 $R^2$（CODAP 外部验证） | v2 验证集 $R^2$（hold-out fold） | 变化 |
| --- | --- | --- | --- |
| AT | 0.647 | 0.760 | +0.113 |
| CT | 0.318 | 0.735 | +0.417 |
| pH | -0.002 | 0.773 | +0.775 |

> **说明**：v1 指标来自 CODAP 独立站点的外部验证（第三版），v2 指标来自 10-fold 内部 hold-out fold。两者验证集不同，不可直接等值比较，但趋势表明 v2 方法（动态 AOU + 盐度归一化 + 多算法集成 + 直接 pH 模型）在各目标变量上均有显著提升。

---

### 产出文件

| 路径 | 说明 |
| --- | --- |
| `2-output/model_comparison_report.csv` | 全模型对比指标表 |
| `2-output/best_models/AT_surface_*.json/rds` | AT 表层最优模型 |
| `2-output/best_models/CT_surface_*.json/rds` | CT 表层最优模型 |
| `2-output/best_models/pH_direct_*.json/rds` | pH 直接反演最优模型 |
| `2-output/best_models/*_ensemble.rds` | 各特征集集成模型 |
| `2-output/best_models/all_ensembles.rds` | 全部集成模型汇总 |
| `1-data/processed/training_dataset_enhanced.rds` | 增强训练集（4,436 行） |


---

### 结论与建议

1. **直接 pH 反演可行**：pH_direct 模型 $R^2$ = 0.773（RMSE = 0.045），避免了传统 AT→CT→PyCO2SYS 传导链的误差累积，建议 v2 重构中优先使用直接 pH 输出。
2. **CT 提升显著**：CT $R^2$ 从 v1 的 0.318 提升至 0.735，主要收益来自动态 AOU 和盐度归一化特征。
3. **集成策略有效但非一致最优**：在 7 个特征集中，Ranger 单独在 5 个上表现最佳，集成模型的优势主要体现在稳定性（降低过拟合风险），建议在 4D 重构中使用集成模型以获得更稳健的输出。
4. **Subsurface 样本不足**：$> 200$ m 层仅 40 个验证样本，结果置信度有限。后续可考虑增加深层 GLODAP 站点或调整分层策略。
5. **下一步**：运行 Step 6 (v2 4D 重构)，生成 1993–2024 逐月 NetCDF 输出，并使用 CODAP 独立站点进行外部验证。

---


### 重建变慢的核心原因

**核心原因**：v2 比 v1 多了 15 倍模型推断量，且 ranger 比 xgboost 慢 10 倍。


#### v1 vs v2 每月推断量对比


| 指标 | v1 | v2 | 倍数 |
|-|-|-|-|
| **模型预测次数/月** | 2 次 | 30 次 | 15x |
| **模型类型** | 仅 xgboost | xgboost + lightgbm + ranger | — |
| **单次耗时（15M 行）** | 1.2 分钟 | xgb 1.2m / lgbm 1.1m / ranger 12m | ranger 10x |
| **推断总耗时/月** | ~2.4 分钟 | ~143 分钟 | 60x |
| **总耗时/月** | ~47 分钟 | ~3.3 小时 | 4.2x |


#### 为什么 ranger 这么慢？


ranger（随机森林）预测 100K 行：4.7 秒，xgboost：0.5 秒。ranger 需要在 500 棵决策树中逐棵遍历，每棵树独立判断。xgboost 的 C++ 后端用向量化指令批量推理。15M 行 × 10 次集成调用 = ranger 贡献了约 120 分钟/月（占总推断的 84%）。


### 已实施的两项推理加速优化


1. 去冗余 — 改变推断顺序：nAT/nCT 优先 → 仅在盐度 ≤5 或 nAT 缺失时回退 AT/CT

   - 省去 2 次 10M 行的全量 predict_ensemble（AT_surface + CT_surface）
   - 节省 ~24 分钟/月
2. ranger 矩阵输入 — data=X → data=as.matrix(X)

   - 节省 ~2 分钟/月

| 指标 | 优化前 | 优化后 |
| --- | --- | --- |
| predict_ensemble 调用/月 | 10 次全量 | 5 次全量 + 微量回退 |
| 预估推断耗时 | ~143 分钟 | ~117 分钟 |
| 预估总耗时/月 | ~3.3 小时 | ~2.8 小时 |
| 384 月 × 4 并行 | ~13.6 天 | ~11.2 天 |
