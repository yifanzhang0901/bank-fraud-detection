# Model Card

## Model

A random forest trained on the public ULB credit-card fraud dataset. It ranks transactions and flags those above a selected threshold for a simulated manual-review queue.

| Item | Value |
|---|---|
| Estimator | `RandomForestClassifier` |
| Trees | 250 |
| Maximum depth | 10 |
| Minimum leaf size | 20 |
| Class weights | `balanced_subsample` |
| Threshold | 0.219803 |
| Positive label | `Class = 1` |
| Training environment | Python 3.11.16, scikit-learn 1.9.1 |

The score is not a calibrated probability. The Low, Medium and High bands shown in the app are display categories; the saved review threshold determines the prediction flag.

## Data and inputs

The source file contains 284,807 transactions. Removing 1,081 exact duplicates leaves 283,726 rows.

| Split | Rows | Fraud cases |
|---|---:|---:|
| Training | 170,235 | 342 |
| Validation | 56,745 | 57 |
| Test | 56,746 | 74 |

Raw inference inputs are `Time`, `V1`-`V28` and `Amount`. Model inputs are `V1`-`V28`, `Time_hours`, `Amount` and `is_zero_amount`. Time is elapsed seconds from the beginning of the dataset, rather than a clock timestamp. The PCA components have no supported direct business meanings.

## Selection

Model parameters are chosen using the training period and an internal chronological validation split. Final model and threshold selection use the separate validation period, requiring recall >=80% and review rate <=0.5%, then maximizing precision. These constraints are experiment assumptions.

The selected threshold, feature order and model SHA-256 are stored with the evaluation metadata. Loading the model checks these values before prediction.

## Held-out test results

| Metric | Result |
|---|---:|
| Average precision (AP) | 0.8002 |
| ROC-AUC | 0.9871 |
| Precision | 52.17% |
| Recall | 81.08% |
| F1 | 0.6349 |
| Review rate | 0.203% |
| TP / FP / FN / TN | 60 / 55 / 14 / 56,617 |

AP uses `average_precision_score`. The field is named `PR_AUC` in existing CSV and JSON artifacts. Review rate is the fraction of all transactions flagged, not the false-positive rate.

The fourth chronological test window has AP 0.5366 and recall 54.55%, with only 11 fraud cases. This decline limits what can be concluded from the overall result.

## Explanation and monitoring

The notebooks compare MDI, permutation importance and SHAP. SHAP values are contributions to the fitted model score, not causal explanations of fraud.

The batch monitoring utility checks fields, missing values, duplicates, feature and score PSI, and review-rate changes. With labels, it also reports AP, precision and recall. Elapsed time is shown as coverage but excluded from PSI because later chronological batches necessarily have larger values.

## Limitations

- The dataset spans approximately two days in 2013 and cannot establish current or long-term performance.
- Validation and test sets contain few fraud cases, especially within smaller windows.
- Anonymous PCA features limit interpretation and subgroup analysis.
- Account, device, merchant and network relationships are unavailable.
- Scores are not probability-calibrated.
- The project has not been evaluated as a live banking or payment system.

## Files

- Model: `models/final_fraud_model.joblib`
- Feature order and threshold: `reports/outputs/final_feature_contract.json`
- Selection record: `reports/outputs/final_decision_lock.json`
- Evaluation: `reports/outputs/final_evaluation_metadata.json`
- Monitoring reference: `reports/outputs/monitoring_reference.json`
