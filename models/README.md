# 模型目录

存放训练好的模型文件。

## 负荷预测模型

- **模型文件**：`load_models/` 下（LightGBM `.txt`、XGBoost `.json`）
- **效果与方法说明**：见 **[MODEL_PERFORMANCE_AND_METHODS.md](MODEL_PERFORMANCE_AND_METHODS.md)**，包含：
  - 市场模型（market-only）、企业模型（company-only）、按簇企业模型（company cluster）、统一模型（unified）的效果指标
  - 数据与滞后（D-5）、特征、目标归一化、超参数等训练方法
  - 模型与指标/脚本/配置的对应关系及选型建议

## 聚类模型

- **企业聚类**：`clustering/company_kmeans_pipeline.joblib`（用于按簇训练企业负荷模型）