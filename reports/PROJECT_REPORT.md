# Portfolio Project Summary

## Problem

Build an auditable fraud-risk ranking prototype for an extremely imbalanced transaction dataset. The system should recover most fraudulent transactions while keeping the manual-review workload small.

## Approach

1. Audited data quality, duplicate rows, class imbalance, transaction amount, elapsed time, and anonymized PCA components.
2. Removed fully duplicated rows and created leakage-safe chronological train, validation, and test splits.
3. Compared a dummy classifier, an amount rule, logistic regression, Random Forest, and HistGradientBoosting.
4. Selected the model and operating threshold using validation data under recall and review-rate constraints.
5. Locked the decision before evaluating the final test set.
6. Added bootstrap uncertainty, chronological stability diagnostics, SHAP, permutation importance, and error analysis.
7. Packaged verified inference code, automated tests, a Streamlit application, and monitoring utilities.

## Final result

The selected regularized Random Forest achieved a test PR-AUC of `0.8002`, recall of `81.08%`, precision of `52.17%`, and a review rate of `0.203%`. It identified 60 of 74 fraud cases while sending 115 of 56,746 transactions to review.

## Most important finding

Aggregate performance was strong, but the fourth chronological window showed a clear decline. The project therefore treats temporal stability as a first-class model risk instead of reporting only a single overall score.

## Engineering deliverables

- Immutable model, feature contract, threshold lock, and SHA-256 verification.
- Single and batch inference with strict schema validation.
- Streamlit application with CSV scoring, downloads, model card, and local SHAP explanations.
- Automated unit, integration, and application smoke tests.
- Reference-based feature, score, review-rate, and delayed-label performance monitoring.

## Scope statement

This is a portfolio demonstration based on public anonymized data. It supports risk ranking and manual-review prioritization only; it is not a production payment-blocking system.
