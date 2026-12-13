# Experiment Report

## Question

How well can supervised models identify rare fraudulent transactions while keeping the number of flagged transactions small?

The experiment uses the public ULB credit-card dataset. Fraud is rare, and the available fields describe individual transactions rather than customer histories. Accuracy alone is not useful: a model predicting every validation transaction as legitimate would be 99.90% accurate and detect no fraud.

## Data preparation

The raw file has 284,807 rows and 492 fraud cases. Removing 1,081 exact duplicates leaves 283,726 rows and 473 fraud cases. Sorting by elapsed time gives training, validation and test periods of 170,235, 56,745 and 56,746 rows, with 342, 57 and 74 fraud cases respectively.

Features are derived from the transaction row. Scaling is fitted on training data. Class weights address imbalance during fitting; resampling is not used. The test period is reserved for evaluating the selected model and threshold.

## Model comparison

The dummy classifier has validation AP 0.0010, equal to validation fraud prevalence. An amount-only rule has AP 0.0024. Logistic regression improves validation AP to 0.7550, showing that the anonymized features contain considerably more signal than the amount rule alone.

Random forest and histogram gradient boosting are compared using a small parameter search on an internal chronological split of the training period. The family candidates are then compared on the separate validation period.

For final threshold selection, require recall >=80% and review rate <=0.5%, then maximize precision. The review limit and recall target are experiment assumptions. Each row below uses that model's best eligible threshold; these are not results at a common 0.5 threshold.

| Model | Threshold | Validation AP | Precision | Recall | Review flags |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.965741 | 0.7550 | 27.06% | 80.70% | 170 |
| Histogram gradient boosting | 0.738132 | 0.7695 | 41.82% | 80.70% | 110 |
| Random forest | 0.219803 | 0.7641 | 46.46% | 80.70% | 99 |

All three models identify 46 of 57 validation fraud cases at these thresholds. Random forest produces 53 false positives, compared with 64 for gradient boosting and 124 for logistic regression. It is selected for the smaller review queue at the required recall, despite gradient boosting having slightly higher AP.

The final random forest uses 250 trees, maximum depth 10, minimum leaf size 20 and `balanced_subsample` weights.

## Held-out test period

With the saved threshold of 0.219803, random forest flags 115 of 56,746 transactions. Of these, 60 are fraudulent and 55 are legitimate; 14 fraud cases are missed.

| Metric | Estimate | Bootstrap interval |
|---|---:|---:|
| Average precision | 0.8002 | 0.7147-0.8839 |
| Precision | 52.17% | 46.34%-59.26% |
| Recall | 81.08% | 71.62%-89.19% |
| F1 | 0.6349 | 0.5758-0.6948 |

The intervals use 200 stratified bootstrap samples and do not capture long-term temporal dependence or uncertainty on a different population. Review rate is 0.203%, and ROC-AUC is 0.9871.

AP is calculated with scikit-learn's `average_precision_score`. The saved `PR_AUC` field refers to AP, rather than trapezoidal integration of the precision-recall curve.

## Time-window analysis

The test rows are divided into four consecutive windows. Q1-Q4 below are labels for these windows, not calendar quarters.

| Window | Fraud cases | AP | Recall |
|---|---:|---:|---:|
| Q1 | 22 | 0.9100 | 90.91% |
| Q2 | 30 | 0.8184 | 80.00% |
| Q3 | 11 | 0.8737 | 90.91% |
| Q4 | 11 | 0.5366 | 54.55% |

The final window is substantially weaker. Most input-feature PSI values are small, so marginal input drift alone does not explain the change. The small number of positive cases also makes window-level estimates variable. The experiment does not establish the cause of the decline.

The saved batch monitor reports no alerts when comparing the entire test period against validation. That aggregate result does not contradict the Q4 diagnostic: the checks use different windows and alert definitions. Longer observation periods and rolling validation would be needed before claiming temporal stability.

## Interpretation and application

MDI, permutation importance and SHAP are used to examine the fitted model. V14, V4, V12 and V10 repeatedly appear among important features, but anonymous PCA components cannot be given customer or device meanings. SHAP contributions do not establish causation.

The Streamlit app uses the saved model for individual and CSV batch predictions, with input checks, downloads and local SHAP explanations. It is a scoring demonstration, not evidence of a live bank deployment.

## Reproduction

The six notebooks contain the analysis, code and saved outputs. Metrics and selection records are in `reports/outputs/`; plots are in `reports/figures/`. Restore `data/raw/creditcard.csv` and use the documented Python environment to repeat training. The app and artifact checks can run using the included final model and sample transactions.
