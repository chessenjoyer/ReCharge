# Peng protocols | Which numbers are comparable?

The [published study](https://doi.org/10.3390/en19204805) supports two different checks. One uses 16 descriptors and their observable history. The other requires a current trace and evaluates a subset of records after calibration.

## Six regimes and 5,587 test observations

| Regime | Records | Peng RMSE | Baseline | With filters | Extended |
|---|---:|---:|---:|---:|---:|
| 2C | 750 | 0.830 | 0.7868 / 0.6255 | 0.7554 / 0.5788 | 0.8583 / 0.6785 |
| 3C | 699 | 0.780 | 0.9564 / 0.8637 | 1.0055 / 0.9263 | 0.8777 / 0.7702 |
| R2.5 | 1 123 | 0.841 | 0.6755 / 0.5560 | 0.6879 / 0.5765 | 1.1163 / 1.0418 |
| R3 | 1 208 | 1.177 | 0.5451 / 0.4754 | 0.4585 / 0.4106 | 0.5662 / 0.4901 |
| RW | 344 | 0.607 | 0.6333 / 0.5537 | 0.6295 / 0.5472 | 0.5770 / 0.4350 |
| satellite | 1 463 | 0.926 | 1.0112 / 0.7913 | 0.9212 / 0.7101 | 0.8846 / 0.6949 |
| Six-regime mean | 5 587 total | 0.8602 | 0.7681 / 0.6443 | **0.7430 / 0.6249** | 0.8133 / 0.6851 |

## Current integration on three regimes

| Regime | Calibration / test | Reference ηq | Corrected |
|---|---:|---:|---:|
| 2C | 561 / 550 | 0.08838 / 0.06584 | 0.07432 / 0.05380 |
| 3C | 1 088 / 399 | 0.25161 / 0.22409 | 0.15496 / 0.12271 |
| R2.5 | 551 / 923 | 0.80784 / 0.74595 | 0.13937 / 0.09935 |
| Three-regime mean | 2 200 / 1 872 total | 0.38261 / 0.34530 | **0.12288 / 0.09195** |

The correction reduces average RMSE from 0.38261 to 0.12288 in the second task. It uses additional measurements, 2,200 calibration rows and only 1,872 test observations. Comparing that result to the six-regime score as if only the estimator changed would overstate the improvement.

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

```bash
python -m experiments.online_comparisons.replay
python -m pytest -q experiments/online_comparisons
```

## Files and provenance

- [`summary.csv`](summary.csv)
- [`early.csv`](early.csv)
- [`lock.json`](lock.json)
- [`../xjtu_transfer_boost/results/test.csv.gz`](../xjtu_transfer_boost/results/test.csv.gz)
- [`replay.py`](replay.py)
- [`other_cell_errors.csv`](other_cell_errors.csv)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/online_comparisons/README.md)
