# Raw Data

Download the [ULB credit-card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place the original file at:

```text
data/raw/creditcard.csv
```

Expected columns are `Time`, `V1`-`V28`, `Amount` and `Class`. The preprocessing notebook reads this file and writes derived splits to `data/processed/`.

Dataset CSV files are excluded from Git. The saved final model can be used by the app without restoring the training data.
