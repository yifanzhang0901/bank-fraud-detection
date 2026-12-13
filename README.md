# Credit Card Fraud Detection

Classification experiments on the public ULB credit-card transaction dataset, with a Streamlit app for scoring individual transactions and CSV files.

The project compares an amount-based rule, logistic regression, random forest and histogram gradient boosting. Models are evaluated on later transactions, and the classification threshold is selected by balancing fraud recall against the number of transactions sent for review.

## Data

Download [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place `creditcard.csv` in `data/raw/`.

The original dataset contains 284,807 transactions, including 492 fraud cases, over approximately two days. `V1`-`V28` are anonymized PCA components; `Time` is elapsed seconds and `Amount` is the transaction amount. `Class` is the fraud label.

After removing 1,081 exact duplicate rows, the records are split in chronological order:

| Split | Transactions | Fraud cases |
|---|---:|---:|
| Training | 170,235 | 342 |
| Validation | 56,745 | 57 |
| Test | 56,746 | 74 |

Raw and processed datasets are excluded from the repository. The saved final model and a four-row sample file are included, so the app can run without downloading the full dataset.

## Run the app

Use Python 3.11. The saved model was trained with scikit-learn 1.9.1; use the versions in `requirements.txt` when loading it.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

On Windows, `run_app.bat` starts the app using the `fraud-detection` Conda environment. To create that environment first:

```bash
conda create -n fraud-detection python=3.11
conda activate fraud-detection
python -m pip install -r requirements.txt
```

The app supports individual predictions, CSV batch scoring, result downloads and local SHAP explanations. Try `examples/sample_transactions.csv` in the **Batch scoring** tab.

## Model selection

Preprocessing uses row-level features only. Logistic regression uses scaled PCA features, elapsed time, log-transformed amount and a zero-amount indicator. Tree models use the PCA features, elapsed time, amount and a zero-amount indicator. Scaling is fitted on training data.

Tree hyperparameters are compared on an internal chronological split of the training period. The following results use the separate validation period. For each model, the threshold maximizes precision subject to recall of at least 80% and a review rate of at most 0.5%.

| Model | Average precision | Precision | Recall | Review rate |
|---|---:|---:|---:|---:|
| Logistic regression | 0.7550 | 27.06% | 80.70% | 0.300% |
| Histogram gradient boosting | 0.7695 | 41.82% | 80.70% | 0.194% |
| Random forest | 0.7641 | 46.46% | 80.70% | 0.174% |

Gradient boosting has the highest validation average precision. Random forest is selected because it gives higher precision and a smaller review queue at the required recall. The 80% recall target and 0.5% review budget are experiment assumptions, not requirements supplied by a bank.

The selected random forest has 250 trees, `max_depth=10`, `min_samples_leaf=20` and `class_weight="balanced_subsample"`. Its selected threshold is `0.219803`.

## Test results

The selected model and threshold are then evaluated on the held-out test period.

| Metric | Result |
|---|---:|
| Average precision (AP) | 0.8002 |
| ROC-AUC | 0.9871 |
| Precision | 52.17% |
| Recall | 81.08% |
| F1 | 0.6349 |
| Transactions flagged for review | 115 / 56,746 (0.203%) |
| Fraud cases detected | 60 / 74 |
| False positives / false negatives | 55 / 14 |

AP is calculated with scikit-learn's `average_precision_score`. Existing CSV and JSON files use the key `PR_AUC` for this value; it is not a trapezoidal integration of the precision-recall curve. Review rate means the proportion of all transactions flagged, rather than the false-positive rate.

![Test results](reports/figures/final_test_evaluation.png)

The final test window performs worse than the earlier windows: AP is 0.5366 and recall is 54.55%, based on 11 fraud cases. The overall result therefore does not establish stable performance over time. [The experiment report](reports/PROJECT_REPORT.md) discusses the comparison, uncertainty and limitations.

## Reproduce the experiments

After restoring the raw CSV, run the notebooks in order:

1. `01_eda.ipynb`: data quality, class balance and transaction distributions.
2. `02_data_preprocessing.ipynb`: duplicate removal, features and chronological splits.
3. `03_baseline_model.ipynb`: dummy, amount-rule and logistic-regression baselines.
4. `04_tree_models.ipynb`: random forest, gradient boosting and parameter comparison.
5. `05_final_evaluation.ipynb`: threshold selection and held-out evaluation.
6. `06_explainability.ipynb`: feature importance, SHAP and error analysis.

The final-evaluation notebook checks the saved model, threshold and data fingerprints before reusing an existing decision. Reproducing training on a different library version can produce different model files and hashes.

```bash
python -m pytest
python tools/audit_project.py
```

The same checks are configured in `.github/workflows/tests.yml`. For batch drift checks, see [monitoring instructions](reports/MONITORING_RUNBOOK.md).

## Files

| Path | Contents |
|---|---|
| `notebooks/` | Analysis and training notebooks, with saved outputs |
| `src/` | Model loading, input validation, prediction and monitoring |
| `app/` | Streamlit interface |
| `tests/` | Prediction, validation, application and monitoring tests |
| `models/final_fraud_model.joblib` | Saved random forest |
| `reports/figures/` | Experiment plots |
| `reports/outputs/` | Metrics, thresholds and model metadata |
| `MODEL_CARD.md` | Model inputs, intended use and limitations |
| `PROJECT_PLAN.md` | Experiment design and selection decisions |

## Limitations

- The data covers roughly two days in 2013. It cannot establish performance on current transactions or long-term fraud patterns.
- The validation and test periods contain only 57 and 74 fraud cases, so estimates have considerable uncertainty.
- The dataset has no account, device or merchant identifiers. Entity-level behavior and network features are not part of this experiment.
- PCA components do not have supported business names. SHAP explains model contributions, not causes of fraud.
- Scores are not calibrated fraud probabilities. This is an offline experiment and scoring demo, not a deployed payment decision service.
