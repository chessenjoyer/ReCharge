# XJTU | Does pooled training need larger models?

Fit on the development cells of all six regimes, using the [pooled protocol](../xjtu_pooled_physics/METHOD.md). Keep blend weights fixed at 48% TabPFN, 18% MLP, 14% PINN4SOH, 13% filtered CatBoost and 7% RBF. Screen individual changes, then assess 432 combinations on validation cells. The [validation tables](TABLES.md) show which regimes benefit.

The selected combination uses a 64–32 MLP, tree depth 9 and 960 RBF centers. Mean validation RMSE / MAPE changes from 1.3491 / 1.0304 to 1.3246 / 1.0106. R2.5 deteriorates on both measures. The search covers a finite set of widths and training budgets, so it cannot locate a general capacity limit.

## Held-out evaluation

<!-- xjtu-heldout:start -->

Across 5,587 test cycles, the tuned pooled ensemble reduced mean RMSE by **1.51%** and mean MAPE by **1.77%** relative to the previous pooled ensemble. Both errors fell in 4 of 6 regimes. The previous ensemble had lower errors on both metrics in R2.5 and RW. The [validation settings and weights](https://github.com/chessenjoyer/ReCharge/blob/369c9c2/experiments/xjtu_capacity/results/selection.json) were frozen before this test.

| XJTU regime | Test cells | Cycles | Previous ensemble, test RMSE / MAPE | Tuned ensemble, test RMSE / MAPE |
|---|---:|---:|---:|---:|
| 2C | 2 | 750 | 0.8258 / 0.6369 | **0.7969 / 0.6179** |
| 3C | 3 | 699 | 0.7776 / 0.6865 | **0.7391 / 0.6661** |
| R2.5 | 2 | 1,123 | **0.7441 / 0.6180** | 0.7495 / 0.6187 |
| R3 | 2 | 1,208 | 1.0049 / 0.8513 | **0.9931 / 0.8220** |
| RW | 2 | 344 | **0.6777 / 0.5114** | 0.6902 / 0.5322 |
| satellite | 2 | 1,463 | 0.7476 / 0.5500 | **0.7365 / 0.5289** |
| **Mean across six regimes** | 13 | 5,587 | 0.7963 / 0.6424 | **0.7842 / 0.6310** |

<!-- xjtu-heldout:end -->

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

### Replay the capacity search

```bash
python -m experiments.xjtu_capacity.run
```

### Optional training run

```bash
python -m experiments.xjtu_capacity.run --refit --artifacts artifacts --pgkan-source path/to/PGKAN --destination runs/xjtu_capacity
```

### Replay the held-out comparison

```bash
python -m experiments.xjtu_capacity.heldout
```

### Optional refit of the selected models

```bash
python -m experiments.xjtu_capacity.refit_selected --artifacts artifacts --output runs/xjtu_holdout
python -m experiments.xjtu_capacity.heldout --components runs/xjtu_holdout/selected_components_test.csv.gz --output runs/xjtu_holdout
```

## Files and provenance

- [`results/by_group.csv`](results/by_group.csv)
- [`results/paper_parameters.csv`](results/paper_parameters.csv)
- [`../../README.md`](../../README.md)
- [`results/heldout_comparison.csv`](results/heldout_comparison.csv)
- [`results/heldout_by_seed.csv`](results/heldout_by_seed.csv)
- [`results/heldout_by_cell.csv`](results/heldout_by_cell.csv)
- [`results/heldout_predictions.csv.gz`](results/heldout_predictions.csv.gz)
- [`../xjtu_pooled_physics/results/weights.json`](../xjtu_pooled_physics/results/weights.json)
- [`results/selection.json`](results/selection.json)
- [`results/paper_fits.csv`](results/paper_fits.csv)
- [`../xjtu_pooled_physics/README.md`](../xjtu_pooled_physics/README.md)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_capacity/README.md)
