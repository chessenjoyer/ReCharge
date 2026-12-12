# XJTU | Smoothing a prediction stream without regime labels

All six regimes occur in development. At prediction time we withhold the regime code. An [unseen-regime test](../xjtu_unseen_regime/README.md) instead excludes an entire regime from training.

Among Ridge, HistGB, MLP, CatBoost and TabPFN, moving weight in whole percentage points reduces the worse of two validation error ratios against TabPFN. The selected mixture is 57% TabPFN and 43% CatBoost. A causal smoother changes validation RMSE / MAPE from 1.4448 / 1.1017 to 1.4299 / 1.0953.

| Regime | Hidden | Hidden, smoothed | Known, unsmoothed | Known, five models |
|---|---:|---:|---:|---:|
| 2C | 0.7259 / 0.6119 | 0.6900 / 0.5942 | 0.7420 / 0.5792 | 0.7969 / 0.6179 |
| 3C | 0.9686 / 0.8407 | 0.9427 / 0.8448 | 0.6529 / 0.5337 | 0.7391 / 0.6661 |
| R2.5 | 0.6925 / 0.5712 | 0.7299 / 0.6175 | 0.6942 / 0.5525 | 0.7495 / 0.6187 |
| R3 | 1.2906 / 1.0692 | 1.2141 / 1.0210 | 1.2979 / 1.0974 | 0.9931 / 0.8220 |
| RW | 0.7686 / 0.6794 | 0.6803 / 0.6101 | 0.7394 / 0.6093 | 0.6902 / 0.5322 |
| satellite | 0.9270 / 0.8192 | 0.8623 / 0.7771 | 0.8791 / 0.7433 | 0.7365 / 0.5289 |
| Mean | 0.8955 / 0.7653 | **0.8532 / 0.7441** | 0.8342 / 0.6859 | 0.7842 / 0.6310 |

Smoothing lowers average test RMSE by 4.72% and MAPE by 2.76%. Both errors increase in R2.5. Compare the two unsmoothed pairs to isolate the regime label. The five-component reference changes the estimator as well. Run `python -m recharge online` for the combined workflow.

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

```bash
python -m recharge online --stage select
python -m recharge online --stage score
```

## Files and provenance

- [`../xjtu_capacity/README.md`](../xjtu_capacity/README.md)
- [`results/plan.json`](results/plan.json)
- [`results/validation.csv`](results/validation.csv)
- [`results/test_cells.csv`](results/test_cells.csv)
- [`results/comparison.csv`](results/comparison.csv)
- [`results/paired_changes.csv`](results/paired_changes.csv)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_online/README.md)
