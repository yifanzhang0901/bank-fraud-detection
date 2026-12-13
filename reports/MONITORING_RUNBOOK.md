# Monitoring Runbook

## Purpose

This runbook describes how to create a reference profile and assess a later transaction batch. Monitoring detects change; it does not automatically retrain, approve, reject, or deploy a model.

## Build the reference profile

Run from the project root after activating the `fraud-detection` environment:

```powershell
python tools/run_monitoring.py --build-reference
```

The default reference is `data/processed/validation.csv`. The command writes `reports/outputs/monitoring_reference.json`.

Delayed-label performance is compared with the validation operating point that was locked before the test set was opened. Final test metrics are reported separately and are never used as the monitoring baseline for that same test batch.

## Monitor a new batch

```powershell
python tools/run_monitoring.py --input path/to/current_transactions.csv
```

The command writes `reports/outputs/latest_monitoring_report.json` and prints the overall status and alert count.

The input must contain `Time`, `V1`–`V28`, and `Amount`. A `Class` column is optional. When `Class` is available, the report also calculates delayed-label PR-AUC, precision, and recall.

## Default alert policy

| Signal | Warning | Alert |
|---|---:|---:|
| Feature or score PSI | `>= 0.10` | `>= 0.20` |
| Review-rate change | Relative change `>= 50%` and absolute change `>= 0.1` percentage points | — |
| PR-AUC relative drop | — | `>= 15%` |
| Precision relative drop | — | `>= 10%` |
| Recall relative drop | — | `>= 10%` |

Thresholds are portfolio defaults and must be reviewed against real operational costs before production use.

## Time treatment

`Time` is elapsed seconds from the first record in this dataset. Later batches necessarily have larger values. Therefore, `Time_hours` is excluded from PSI and is reported separately as minimum time, maximum time, and batch span.

## Response procedure

1. Confirm schema and missing-value checks before interpreting drift.
2. Identify which features or score distributions triggered the alert.
3. Check whether the change is expected because of a new channel, campaign, policy, or data pipeline.
4. When labels are available, compare PR-AUC, precision, recall, and review rate.
5. Inspect false positives and false negatives by time window.
6. Do not retrain automatically. Open a documented investigation and repeat validation before replacing the locked model.

## Demonstration result

Using the chronological validation split as the reference and the held-out test split as the monitored batch produced:

- Overall status: `PASS`
- Score PSI: `0.0063`
- Review rate: `0.174%` to `0.203%`
- Test PR-AUC: `0.8002`
- Test precision: `52.17%`
- Test recall: `81.08%`
- Alerts: `0`
