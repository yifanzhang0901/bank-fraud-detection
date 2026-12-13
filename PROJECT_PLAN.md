# Experiment Design

## Prediction task

Predict the `Class` label for ULB credit-card transactions using information in the current transaction row. The output is a ranking score and a flag for a simulated review queue.

The available inputs are elapsed time, amount and anonymized PCA components. There are no account, card, merchant, device or geographic identifiers. The experiment therefore does not construct customer histories, device changes, geographic rules or graph features.

## Data preparation

- Keep the raw CSV unchanged.
- Remove exact duplicate rows before chronological splitting.
- Retain zero amounts, which occur in both classes.
- Derive `Time_hours`, `log_amount` and `is_zero_amount` from existing fields.
- Assign approximately 60% / 20% / 20% of rows to training, validation and test periods. Rows at the same boundary timestamp go into the later split.
- Fit scaling on training data only. The experiment uses class weights rather than SMOTE or other resampling.

## Comparison sequence

1. Establish dummy and amount-rule baselines.
2. Fit class-weighted logistic regression using a scaling pipeline.
3. Compare random forest and histogram gradient boosting on an internal chronological split of the training period.
4. Within each tree family, consider candidates within 0.01 AP of the best internal-validation score, then prefer the smaller train-validation gap.
5. Evaluate the resulting candidates on the separate validation period and select their classification thresholds.

## Threshold selection

The experiment requires validation recall of at least 80% and a review rate no greater than 0.5%. Among eligible model-threshold pairs, choose the highest precision, then the smaller review rate and higher AP as tie-breakers.

These are explicit experiment assumptions. They are not observed review capacity or fraud-loss estimates from a bank. Review rate is `(TP + FP) / all transactions`, whereas false-positive rate is `FP / all legitimate transactions`.

Random forest identifies 46 of 57 fraud cases, with 53 false positives and 99 total review flags. Its validation counts are TP=46, FP=53 and FN=11. Its precision is 46.46%, compared with 41.82% for gradient boosting and 27.06% for logistic regression at their eligible thresholds.

## Evaluation and interpretation

Initial exploratory analysis summarizes the full source file. Model and threshold selection use training and validation results; the reported held-out test metrics are not used to choose parameters or thresholds.

The model and threshold are saved before test evaluation. Test results are used for reporting, error analysis and time-window diagnostics, not for selecting another threshold.

Average precision is calculated with `average_precision_score`; saved artifacts call the field `PR_AUC`. ROC-AUC, precision, recall, F1, review rate and confusion counts provide additional context. Bootstrap intervals and four chronological test windows show variation that the overall score can hide.

MDI, permutation importance and SHAP describe how the fitted model uses its inputs. Since the PCA features are anonymous, their contributions cannot be translated into device, customer or merchant explanations.

## Further experiments

The most useful next step is evaluation on a longer time span with rolling chronological validation. Probability calibration would require a separate development procedure and subsequent holdout evaluation. Account or network features would require a different dataset with the relevant identifiers.
