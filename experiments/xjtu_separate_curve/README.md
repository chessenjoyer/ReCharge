# XJTU | A degradation curve per regime

Fit the [same bounded correction](../xjtu_transfer_pinn/README.md) separately within each regime. Keep the correction limit at 0.10. A constant regime indicator means the deployment system must know which local network to use.

| Regime | Development / test cells | All training rows | Peng context | Epochs, full / capped |
|---|---:|---:|---:|---:|
| 2C | 6 / 2 | 2 219 | 2 048 | 360 / 360 |
| 3C | 12 / 3 | 2 788 | 2 048 | 360 / 360 |
| R2.5 | 6 / 2 | 3 311 | 2 048 | 40 / 40 |
| R3 | 6 / 2 | 3 367 | 2 048 | 40 / 40 |
| RW | 6 / 2 | 1 191 | 1 191 | 40 / 40 |
| satellite | 6 / 2 | 4 683 | 2 048 | 360 / 40 |

Using all labeled rows gives validation RMSE / MAPE of 1.3186 / 1.0656. The capped context scores 1.3285 / 1.0610 and the pooled model with a known regime scores 1.1461 / 0.8362. Epoch choices reach the edges of the search grid. The training budgets differ.

Before saving predictions, truncate each held-out history halfway and recompute. Features must match exactly and the overlapping predictions must agree within 0.000001 SoH units. Join the measured capacities only after prediction.

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```powershell
python -m experiments.xjtu_separate_curve.experiment --artifacts ../artifacts
```

## Files and provenance

- [`results/selection.json`](results/selection.json)
- [`results/trials.csv`](results/trials.csv)
- [`results/validation.csv.gz`](results/validation.csv.gz)
- [`results/test.csv.gz`](results/test.csv.gz)
- [`results/contexts.csv`](results/contexts.csv)
- [`results/prefix_checks.csv`](results/prefix_checks.csv)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_separate_curve/README.md)
