# Raw Data Setup

Download the public ULB credit-card fraud dataset and place the original file here as:

```text
data/raw/creditcard.csv
```

The expected columns are `Time`, `V1`–`V28`, `Amount`, and `Class`. Do not modify the original CSV. The preprocessing notebook writes derived data only to `data/processed/`.

The raw and processed CSV files are intentionally excluded from version control because of their size. A fresh project checkout must restore the raw dataset before running the notebooks.
