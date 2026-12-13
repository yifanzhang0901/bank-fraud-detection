# Batch Monitoring

The monitoring utility compares a CSV batch with a saved reference distribution. It reports data quality, distribution changes, review rate and, when labels are supplied, model performance.

## Build a reference

After running the preprocessing notebook, run from the project root:

```bash
python tools/run_monitoring.py --build-reference
```

The default reference is `data/processed/validation.csv`. The command writes `reports/outputs/monitoring_reference.json`. A reference is already included for the saved final model.

## Check a batch

```bash
python tools/run_monitoring.py --input examples/sample_transactions.csv
```

For an evaluation batch after reproducing preprocessing:

```bash
python tools/run_monitoring.py --input data/processed/test.csv
```

Required fields are `Time`, `V1`-`V28` and `Amount`. `Class` is optional. Without labels the report covers input quality and score distributions; with labels it also calculates AP, precision and recall. Results are written to `reports/outputs/latest_monitoring_report.json`.

## Alert settings

| Check | Warning | Alert |
|---|---:|---:|
| Feature or score PSI | >=0.10 | >=0.20 |
| Review-rate change | Relative change >=50% and absolute change >=0.1 percentage points | - |
| AP relative drop | - | >=15% |
| Precision relative drop | - | >=10% |
| Recall relative drop | - | >=10% |

These values are experiment settings, not universal cutoffs. The `PR_AUC` field stores average precision calculated with `average_precision_score`.

`Time_hours` is excluded from PSI because elapsed time increases in every later chronological batch. Its range is reported separately.

## Saved validation-to-test comparison

The included report compares the complete test period with the validation reference:

- Status: `PASS`, with zero alerts.
- Score PSI: 0.0063.
- Review rate: 0.174% in validation and 0.203% in test.
- Test AP: 0.8002; precision: 52.17%; recall: 81.08%.

This aggregate comparison does not establish stability within the test period. The separate Q4 diagnostic in the experiment report identifies a decline in the final window.

## Investigating a change

Check schema and missing values first, then inspect which features or scores changed. Compare performance only when labels are available and examine false positives and false negatives by time window. The script reports changes; it does not retrain or replace the model.
