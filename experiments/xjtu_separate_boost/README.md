# XJTU | Separate CatBoost models with capped labels

Train one model per known regime. Cap the final training sample at 2,048 labels per regime, with 1,191 available in RW. A cell can contribute an observable history between labeled observations. The choice of tree count uses validation data.

| Regime | Final training labels | Trees | Validation RMSE / MAPE |
|---|---:|---:|---:|
| 2C | 2 048 | 500 | 0.6975 / 0.5309 |
| 3C | 2 048 | 500 | 1.5438 / 1.2086 |
| R2.5 | 2 048 | 100 | 1.7525 / 1.2260 |
| R3 | 2 048 | 500 | 1.3658 / 1.0966 |
| RW | 1 191 | 500 | 1.3243 / 0.8569 |
| satellite | 2 048 | 500 | 1.9429 / 1.5715 |
| Mean | | | **1.4378 / 1.0818** |

The [pooled model](../xjtu_transfer_boost/README.md) scores 1.3146 / 0.9851 against 1.4378 / 1.0818 here. Separate training wins in 2C, 3C and RW. The comparison also changes the number of labels and whether tree counts are shared. Use the [stream results](../xjtu_stream/README.md) for the corresponding held-out comparison.

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```bash
python -m experiments.xjtu_separate_boost.experiment --artifacts ../artifacts
```

## Files and provenance

- [`../xjtu_separate_curve/README.md`](../xjtu_separate_curve/README.md)
- [`results/trials.csv`](results/trials.csv)
- [`results/selection.json`](results/selection.json)
- [`results/contexts.csv`](results/contexts.csv)
- [`results/prefix_checks.csv`](results/prefix_checks.csv)
- [`results/validation.csv.gz`](results/validation.csv.gz)
- [`results/test.csv.gz`](results/test.csv.gz)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_separate_boost/README.md)
