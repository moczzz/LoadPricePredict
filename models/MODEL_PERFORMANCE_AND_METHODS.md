# 负荷预测模型效果与方法说明

本文档汇总当前项目中所有负荷预测模型的效果指标与训练方法，便于复现与选型。  
**数据与约束**：2023–2025 年负荷数据，**D-5 数据滞后**（仅使用截至预测日 D-5 的数据）；评估指标为 MAE、RMSE、MAPE。

---

## 一、模型与指标总览

### 1.1 市场负荷模型（Market-Only）

仅使用全市场特征预测统调负荷，按**时间顺序**划分 **训练 60% / 验证 20% / 测试 20%**，验证集用于早停，**测试集仅用于最终评估**（训练与早停未使用）。

| 模型 | 验证集 MAE | 验证集 RMSE | 验证集 MAPE | 测试集 MAE | 测试集 RMSE | 测试集 MAPE |
|------|------------|-------------|-------------|------------|-------------|-------------|
| LightGBM | 3513.13 | 5034.62 | 4.08% | **5527.25** | **7568.28** | **5.13%** |
| XGBoost  | 3495.20 | 5025.79 | 4.07% | **5534.08** | **7595.64** | **5.14%** |

- **方法**：独立市场模型（方法二）；特征：时间 + 滞后（lag_5d/6d/7d）+ 滚动；目标缩放 `market_target_scale=100000`。
- **脚本**：`scripts/training/train_market_only_lgbm.py`，`train_market_only_xgboost.py`
- **配置**：`configs/training/load_independent_model.yaml`
- **模型文件**：`load_models/market_only_load_lgbm.txt`，`market_only_load_xgboost.json`
- **说明**：测试集为时间上最后 20% 数据，误差高于验证集属正常；**以测试集指标为对外报告效果**。

---

### 1.2 企业负荷模型（Company-Only）

全企业共用一个模型，仅使用企业特征长表；按时间划分训练/验证集（无单独测试集）。

| 模型 | MAE | RMSE | MAPE |
|------|-----|------|------|
| LightGBM | 0.0512 | 0.205 | 304.52% |
| XGBoost  | 0.0503 | 0.195 | 300.96% |

- **方法**：独立企业模型（方法二）；特征与企业聚类模型一致（含气温等）；目标缩放 `company_target_scale=10`。
- **说明**：MAPE 受大量接近零的负荷点影响被放大，**更建议看 MAE/RMSE**。
- **脚本**：`scripts/training/train_company_only_lgbm.py`，`train_company_only_xgboost.py`
- **模型文件**：`load_models/company_only_load_lgbm.txt`，`company_only_load_xgboost.json`

---

### 1.3 按聚类簇企业模型（Company Cluster）

对企业做**日曲线聚类**（PCA + KMeans，k=3），按簇分别训练 LGBM/XGBoost，严格 D-5 滞后，训练/验证按时间划分。

| 簇 ID | 模型 | MAE | RMSE | MAPE | 训练样本 | 验证样本 |
|-------|------|-----|------|------|----------|----------|
| 0 | LightGBM | 0.132 | 0.371 | 752.72% | 1,365,644 | 341,412 |
| 0 | XGBoost  | 0.360 | 0.812 | 4652.95% | 1,365,644 | 341,412 |
| 1 | LightGBM | 0.0427 | 0.203 | 273.21% | 1,600,000 | 400,000 |
| 1 | XGBoost  | 0.0429 | 0.206 | 254.55% | 1,600,000 | 400,000 |
| 2 | LightGBM | **0.0231** | **0.0800** | **150.10%** | 1,600,000 | 400,000 |
| 2 | XGBoost  | **0.0232** | **0.0802** | **145.51%** | 1,600,000 | 400,000 |

- **方法**：聚类脚本 `scripts/feature_engineering/05_cluster_companies.py`；聚类结果 `processed/.../company_cluster_mapping.parquet`；特征含时间、D-5 滞后、滚动、气温等。
- **脚本**：`scripts/training/train_company_cluster_lgbm.py`，`train_company_cluster_xgboost.py`
- **模型文件**：`load_models/company_cluster_{0,1,2}_lgbm.txt`，`company_cluster_{0,1,2}_xgboost.json`
- **说明**：簇 2 表现最好；簇 0 的 XGBoost MAPE 极高，可能与该簇负荷分布或小分母有关，建议以 MAE/RMSE 为主。

---

### 1.4 统一模型（Unified）

市场 + 企业共用一个模型，长表合并，用 `is_market` 区分来源；目标按来源不同缩放（市场 1e5，企业 10）。

| 模型 | MAE | RMSE | MAPE |
|------|-----|------|------|
| LightGBM | 9.47 | 225.79 | 3.52% |
| XGBoost  | 13.14 | 331.80 | 4.43% |

- **方法**：方法一；验证集 20%，可选 `max_samples` 限制；市场与企业使用不同目标缩放。
- **脚本**：`scripts/training/train_unified_lgbm.py`，`train_unified_xgboost.py`；评估 `eval_unified_lgbm.py`
- **配置**：`configs/training/load_unified_model.yaml`
- **模型文件**：`load_models/unified_load_lgbm.txt`，`unified_load_xgboost.json`
- **说明**：上述为整体验证集指标；分组评估（统调 vs 企业）见 `outputs/metrics/load/unified_lgbm_eval_by_group.csv` 及 `unified_model_methods_summary.md`。

---

## 二、训练方法摘要

### 2.1 数据与滞后

- **数据源**  
  - 市场：`processed/features_engineered/load/market_features.parquet`  
  - 企业：`processed/features_engineered/load/company_features.parquet`  
  - 聚类：同上企业特征 + `company_cluster_mapping.parquet`
- **时间滞后**：`data_latency_days: 5`，即仅使用 ≤（最大日期 - 5 天）的数据，与业务 D-5 一致。

### 2.2 特征（概览）

- **市场/企业共用数值特征**：  
  `time_point, year, month, day, weekday, is_weekend, day_of_year, week_of_year, is_holiday, season, hour, minute, peak_valley_flat, is_workday`  
  以及滞后（如 lag_5d/lag_6d/lag_7d 或 lag_1d/lag_7d）、滚动（rolling_mean/std/max/min/median 的 7d/30d）。
- **企业/聚类模型**：在上基础上可含气温相关（如 temperature, temp_rolling_mean_24h/7d, temp_diff_1h/24h 等），以实际特征表为准。
- **统一模型**：上述数值特征 + 来源标记 `is_market`。

### 2.3 目标与归一化

- **市场**：`normalize_target: true`，`market_target_scale: 100000.0`，即 `y_scaled = load / 100000`。
- **企业**：`company_target_scale: 10.0`，即 `y_scaled = load / 10`。
- **统一模型**：按样本来源分别用上述两个 scale 做缩放，预测后再按 scale 反算回原量纲。

### 2.4 超参数（配置层一致部分）

- **LightGBM**：learning_rate=0.02, num_leaves=127, feature_fraction=0.8, bagging_fraction=0.9, bagging_freq=4, max_depth=-1, n_estimators=2000, early_stopping_rounds=100。
- **XGBoost**：learning_rate=0.02, max_depth=8, subsample=0.9, colsample_bytree=0.8, n_estimators=2000, reg_lambda=1.0, reg_alpha=0.0, tree_method=hist, early_stopping_rounds=100。

具体以各脚本所读配置文件为准。

---

## 三、模型与指标文件对应

| 模型类型 | 指标文件（outputs/metrics/load/） | 模型文件（models/load_models/） |
|----------|-----------------------------------|---------------------------------|
| 市场 LightGBM | market_only_lgbm_metrics.csv（验证）, market_only_lgbm_test_metrics.csv（测试） | market_only_load_lgbm.txt |
| 市场 XGBoost  | market_only_xgboost_metrics.csv, market_only_xgboost_test_metrics.csv | market_only_load_xgboost.json |
| 企业 LightGBM | company_only_lgbm_metrics.csv | company_only_load_lgbm.txt |
| 企业 XGBoost  | company_only_xgboost_metrics.csv | company_only_load_xgboost.json |
| 簇 0/1/2 LGBM | company_cluster_{0,1,2}_lgbm_metrics.csv | company_cluster_{0,1,2}_lgbm.txt |
| 簇 0/1/2 XGBoost | company_cluster_{0,1,2}_xgboost_metrics.csv | company_cluster_{0,1,2}_xgboost.json |
| 统一 LightGBM | unified_lgbm_metrics.csv（及 eval 分组结果） | unified_load_lgbm.txt |
| 统一 XGBoost  | unified_xgboost_metrics.csv | unified_load_xgboost.json |

---

## 四、使用与选型建议

- **统调负荷（市场）**：  
  - 需要**留出测试集评估**时：以 **market-only 测试集** 指标为准（当前约 MAE≈5527, MAPE≈5.13%）。  
  - 与统一模型对比时，可参考 `unified_model_methods_summary.md` 中的分组统调指标。
- **企业负荷**：  
  - 若已跑通聚类管线：优先使用 **company cluster** 中对应簇的模型（簇 2 表现最好）。  
  - 未做聚类时可用 **company-only** 模型；企业侧 MAPE 易被小负荷拉高，建议以 **MAE/RMSE** 为主。
- **统一模型**：适合“一个模型同时出市场+企业”的场景，部署简单；精细对比时需看分组评估结果。

---

**文档生成依据**：  
- 指标来自 `outputs/metrics/load/` 下各 CSV（截至文档编写时）。  
- 方法来自 `configs/training/`、`scripts/training/` 及 `scripts/feature_engineering/05_cluster_companies.py`。  
- 更多方法一 vs 方法二对比见：`outputs/metrics/load/unified_model_methods_summary.md`。
