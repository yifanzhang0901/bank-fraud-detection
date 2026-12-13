# Model Card: Credit Card Fraud Risk Ranking Model

## Model overview

This portfolio model ranks credit-card transactions by fraud risk and recommends a small subset for manual review. It is a supervised binary classifier trained on the public ULB credit-card fraud dataset. It is a demonstration artifact, not a production banking decision system.

| Item | Value |
|---|---|
| Model family | Random Forest |
| Configuration | 250 trees, max depth 10, minimum leaf size 20 |
| Class handling | `balanced_subsample` |
| Decision threshold | `0.219803` |
| Positive class | `Class = 1` (fraudulent transaction) |
| Primary ranking metric | PR-AUC |
| Python version | 3.11.16 |

## Intended use

- Rank transactions by relative fraud risk.
- Prioritize transactions for manual review under a constrained review budget.
- Demonstrate reproducible model selection, threshold locking, explainability, inference, testing, and monitoring.

## Out-of-scope use

- Automatic payment rejection or account closure.
- Real banking, lending, insurance, employment, or law-enforcement decisions.
- Interpreting anonymized PCA components as named customer or transaction attributes.
- Treating the model score as a calibrated fraud probability.

## Data and features

The source dataset contains 284,807 transactions. After removing 1,081 fully duplicated rows, 283,726 records remained. They were split chronologically:

| Split | Rows | Fraud cases |
|---|---:|---:|
| Train | 170,235 | 342 |
| Validation | 56,745 | 57 |
| Test | 56,746 | 74 |

Raw inference inputs are `Time`, `V1`–`V28`, and `Amount`. The model uses `V1`–`V28`, `Time_hours`, `Amount`, and `is_zero_amount`. `V1`–`V28` are anonymized PCA components and have no supported direct business meanings.

## Leakage controls

- Data was split in chronological order.
- Model selection and threshold selection used only training and validation data.
- The final test set was accessed only after the model and decision threshold were locked.
- Test results were not used for retrospective tuning.
- Saved metadata records feature order, model hash, data hashes, environment versions, and the locked threshold.

## Decision policy

The validation policy required recall of at least 80% and a review rate of at most 0.5%, then maximized precision. The selected threshold was `0.219803`.

The Streamlit interface also displays Low, Medium, and High risk bands. These are presentation-oriented bands; only the locked review threshold drives the formal review decision.

## Held-out test performance

| Metric | Result |
|---|---:|
| PR-AUC | 0.8002 |
| ROC-AUC | 0.9871 |
| Precision | 52.17% |
| Recall | 81.08% |
| F1 | 0.6349 |
| Review rate | 0.203% |
| TP / FP / FN / TN | 60 / 55 / 14 / 56,617 |

Bootstrap intervals were calculated for PR-AUC, precision, recall, and F1. Because fraud is extremely rare, accuracy is not used as the primary success metric.

## Explainability

Global MDI importance, permutation importance, SHAP, threshold sensitivity, and error-case analysis are included. `V14`, `V4`, `V12`, and `V10` repeatedly appeared among important features. Local SHAP explanations in the application show statistical contributions to a score; they do not establish causality.

## Stability and monitoring

The fourth chronological test window underperformed the first three windows, particularly for PR-AUC and recall. This is the principal known model risk.

The monitoring module tracks:

- Required fields, missing values, duplicate columns, and duplicate rows.
- PSI for model features except absolute elapsed time.
- Fraud-score PSI and manual-review rate.
- PR-AUC, precision, and recall after delayed labels arrive.
- Alert thresholds and a machine-readable monitoring report.

`Time_hours` is reported as time coverage but excluded from PSI because the dataset's elapsed time must increase in every later chronological batch. Treating it as a stationary feature would create a guaranteed false drift alert.

## Limitations

- Fraud prevalence is extremely low, so metric estimates can vary across small time windows.
- The dataset covers approximately two days and does not represent long-term seasonality.
- PCA anonymization prevents direct operational interpretation and subgroup fairness analysis.
- The model score is not probability calibrated.
- The dataset does not include account, merchant, device, geography, or network relationships.
- Monitoring with labels is delayed until confirmed fraud outcomes become available.

## Ethical and operational safeguards

The model should support trained reviewers, not replace them. Any production adaptation would require privacy review, security controls, audit logging, appeal and override processes, subgroup testing on meaningful attributes, calibration assessment, and continuous monitoring.

## Reproducibility artifacts

- Final model: `models/final_fraud_model.joblib`
- Feature contract: `reports/outputs/final_feature_contract.json`
- Decision lock: `reports/outputs/final_decision_lock.json`
- Final evaluation metadata: `reports/outputs/final_evaluation_metadata.json`
- Monitoring reference: `reports/outputs/monitoring_reference.json`
- Automated tests: `python -m pytest`
