# 银行支付交易异常检测与风险预警系统

这是一个面向数据挖掘、机器学习、风控算法和数据科学岗位的作品集项目。项目使用公开的 ULB 信用卡交易数据，完整展示从数据审查、时间切分、基线模型、树模型优化，到最终评估、模型解释和漂移诊断的机器学习流程。

模型输出用于风险排序和辅助人工审核，不应被视为真实银行生产决策系统。

## 项目目标

- 对每笔交易输出欺诈风险分数和审核建议。
- 在类别极度不平衡的场景下控制误报并保持较高召回率。
- 使用时间顺序切分，降低未来信息泄露风险。
- 使用 PR-AUC、Precision、Recall、F1、审核率和混淆矩阵综合评估模型。
- 保存模型、特征契约、阈值、数据哈希和实验元数据，保证结果可追踪。
- 使用 Permutation Importance、SHAP 和错误案例分析解释模型行为。

## 当前状态

项目的数据科学、工程化、监控和作品集交付内容均已完成。

| 阶段 | 主要内容 | 核心产物 | 状态 |
|---|---|---|---|
| 0. 项目初始化 | 目录、环境、业务目标、依赖 | `README.md`、`PROJECT_PLAN.md`、`requirements.txt` | 已完成 |
| 1. EDA | 数据质量、类别不平衡、金额与时间分布 | `notebooks/01_eda.ipynb` | 已完成 |
| 2. 数据预处理 | 去重、特征构造、时间切分、防泄露 | `notebooks/02_data_preprocessing.ipynb`、三个处理后 CSV | 已完成 |
| 3. 基线模型 | Dummy、金额规则、逻辑回归 | `notebooks/03_baseline_model.ipynb` | 已完成 |
| 4. 树模型与优化 | Random Forest、HistGradientBoosting、时间验证 | `notebooks/04_tree_models.ipynb` | 已完成 |
| 5. 模型选择与最终评估 | 阈值锁定、测试集评估、Bootstrap、时间稳定性 | `notebooks/05_final_evaluation.ipynb` | 已完成 |
| 6. 模型解释与错误分析 | MDI、排列重要性、SHAP、误报漏报、漂移诊断 | `notebooks/06_explainability.ipynb` | 已完成 |
| 7. 工程化与展示应用 | 推理模块、输入校验、自动化测试、Streamlit | `src/`、`tests/`、`app/` | 已完成（7.1–7.3） |
| 8. 监控与项目交付 | 监控代码、模型卡、截图、面试材料 | 报告、模型卡、演示材料 | 已完成 |

## 最终模型结果

最终模型为正则化 Random Forest：

- `n_estimators=250`
- `max_depth=10`
- `min_samples_leaf=20`
- `class_weight="balanced_subsample"`
- 锁定阈值：`0.219803`

最终时间留出测试集结果：

| 指标 | 结果 |
|---|---:|
| PR-AUC | 0.8002 |
| ROC-AUC | 0.9871 |
| Precision | 52.17% |
| Recall | 81.08% |
| F1 | 0.6349 |
| Review rate | 0.203% |
| TP / FP / FN / TN | 60 / 55 / 14 / 56,617 |

测试集只在模型和阈值通过验证集锁定后使用。测试结果未用于重新调参。

## 主要结论

- `V14`、`V4`、`V12`、`V10` 在多种重要性方法中重复出现，是较稳定的重要特征。
- `V1`–`V28` 是匿名 PCA 主成分，只能解释统计影响，不能赋予未经支持的业务含义。
- Q4 时间窗口的 PR-AUC 和 Recall 明显下降，需要在后续监控中重点关注。
- 普通输入特征的 Q4 PSI 均低于 0.10，没有观察到明显的整体输入分布漂移。
- Q4 性能下降可能与欺诈子群变化及该窗口欺诈样本较少有关，不能根据测试集结果回溯调参。

## 项目结构

```text
bank-fraud-detection/
├── data/
│   ├── raw/                         # 原始数据，不直接修改
│   └── processed/                   # 时间切分后的训练、验证和测试数据
├── models/                          # 基线模型、候选模型和最终模型
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_baseline_model.ipynb
│   ├── 04_tree_models.ipynb
│   ├── 05_final_evaluation.ipynb
│   └── 06_explainability.ipynb
├── reports/
│   ├── figures/                     # 项目图表
│   ├── outputs/                     # 指标、元数据、特征契约和监控报告
│   └── screenshots/                 # Streamlit 展示截图
├── src/                             # 推理、输入校验和监控模块
├── tests/                           # 制品、推理、应用和监控测试
├── app/                             # Streamlit 评分与解释应用
├── examples/                        # 可直接上传到应用的演示 CSV
├── tools/                           # 监控命令行入口
├── MODEL_CARD.md
├── PROJECT_PLAN.md
├── README.md
└── requirements.txt
```

## 环境与运行

推荐使用 Python 3.11：

```powershell
conda create -n fraud-detection python=3.11
conda activate fraud-detection
python -m pip install -r requirements.txt
python -m ipykernel install --user --name fraud-detection --display-name "fraud-detection (Python 3.11)"
```

在 VS Code 中选择 `fraud-detection` 内核，并按照 `01` 到 `06` 的顺序运行 Notebook。

原始数据文件不会提交到版本控制。运行 Notebook 前，请将 ULB 数据集原始文件保存为：

```text
data/raw/creditcard.csv
```

字段应包括 `Time`、`V1`–`V28`、`Amount` 和 `Class`。最终推理模型、特征契约、评估元数据、图表和小型报告会保留，以确保克隆项目后仍可启动展示应用。

运行自动化测试：

```powershell
python -m pytest
python tools/audit_project.py
```

启动 Streamlit 展示应用：

```powershell
python -m streamlit run app/streamlit_app.py
```

Windows 用户也可以直接双击项目根目录中的 `启动应用.bat`，无需手动打开和配置 PowerShell。运行期间保留弹出的终端窗口；按 `Ctrl+C` 或关闭窗口即可停止应用。

应用提供单笔交易评分、CSV 批量评分、结果下载、风险等级、单笔 SHAP 解释和模型卡。
可以直接上传 `examples/sample_transactions.csv` 演示批量评分。

创建监控基准并检查新批次：

```powershell
python tools/run_monitoring.py --build-reference
python tools/run_monitoring.py --input data/processed/test.csv
```

监控报告包括字段质量、特征 PSI、风险分数 PSI、审核率，以及标签到达后的 PR-AUC、Precision 和 Recall。

## 已实现的可复现性与防泄露措施

- 原始数据保持只读，处理结果写入 `data/processed/`。
- 使用时间顺序划分训练集、验证集和测试集。
- 模型选择和阈值选择只使用训练集与验证集。
- 测试集只用于最终评估、冻结后的错误分析和漂移诊断。
- 保存数据集 SHA-256、模型 SHA-256、环境版本和特征顺序。
- 最终模型重新加载后验证预测结果一致。
- GitHub Actions 会在 Python 3.11 环境自动安装依赖并运行完整测试。

## 交付材料

- `MODEL_CARD.md`：用途、评估、限制、风险和治理说明。
- `reports/PROJECT_REPORT.md`：项目方法与结果摘要。
- `reports/MONITORING_RUNBOOK.md`：监控命令、阈值和告警处理流程。
- `reports/screenshots/`：展示应用截图。

## 可继续扩展

- 使用更长时间跨度的数据执行滚动验证和概率校准。
- 增加账户、设备、商户和图关系特征。
- 将推理模块封装为 API，并加入容器化和持续集成。
