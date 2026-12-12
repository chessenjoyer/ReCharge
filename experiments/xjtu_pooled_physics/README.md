# XJTU | Including physics-informed candidates after pooling

Can a pooled model exploit the larger set of development cells? Fit candidate estimators across all six regimes, using validation predictions for weight selection. The [method](METHOD.md) details the cell split and search. The [comparison tables](TABLES.md) include controls and per-regime performance.

One shared mixture gives 48% to TabPFN, 18% to MLP, 14% to PINN4SOH, 13% to the filter's CatBoost estimator and 7% to RBF. Its test score is 0.7963 / 0.6424, versus 0.8787 / 0.7542 for the earlier separate ensembles. The RMSE falls below the published Peng column minima in five regimes, with RW the exception.

A pool without explicit physical constraints scores 0.7797 / 0.6227 on these cells. The results favor pooling in this comparison. They do not establish that a physics-informed component is responsible for the gain.

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

### Replay the mixture search

```bash
python -m experiments.xjtu_pooled_physics.run
```

### Optional refit

```bash
python -m experiments.xjtu_pooled_physics.run --refit --artifacts artifacts --pgkan-source path/to/PGKAN --results runs/xjtu_physics/results
```

### Audit the inputs

```bash
python -m experiments.xjtu_pooled_physics.audit --artifacts artifacts
```

## Files and provenance

- [`results/physics_gain_intervals.csv`](results/physics_gain_intervals.csv)
- [`results/remove_one.csv`](results/remove_one.csv)
- [`results/peng_pooled_reference.csv`](results/peng_pooled_reference.csv)
- [`results/comparison.png`](results/comparison.png)
- [`../xjtu_pooled/README.md`](../xjtu_pooled/README.md)
- [`../xjtu_pooled/METHOD.md`](../xjtu_pooled/METHOD.md)
- [`../xjtu_pooled/TABPFN.md`](../xjtu_pooled/TABPFN.md)
- [`results/model_scores.csv`](results/model_scores.csv)
- [`results/by_cell.csv`](results/by_cell.csv)
- [`results/weights.json`](results/weights.json)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_pooled_physics/README.md)
