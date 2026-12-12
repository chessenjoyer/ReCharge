# Does charge balance generalize across datasets?

We refit the tree, BalanceNetwork and their mixture separately within each dataset. This tests a modeling idea across instruments and cell types. A model trained once and applied to another dataset is a different experiment.

| Task | Cells / pairs | Integrated charge | CatBoost | BalanceNetwork | Blend | Network weight |
|---|---:|---:|---:|---:|---:|---:|
| NASA PCoE | 4 / 633 | 9.1367 / 2.3482 | 1.2625 / 1.2190 | 1.8570 / 2.0562 | 1.5208 / 1.6598 | 15.25% |
| CALCE CS2 | 4 / 3911 | 5.0735 / 2.5435 | 0.6198 / 0.5106 | 1.2870 / 0.8646 | 0.5900 / 0.5309 | 17.25% |
| Oxford, 40 mA | 8 / 518 | 4.0303 / 4.5815 | 0.6559 / 0.3864 | 0.5587 / 0.3687 | 0.6811 / 0.4506 | 50.63% |
| Oxford, 1C after 100 cycles | 8 / 467 | 2.7873 / 3.1895 | 0.3476 / 0.2675 | 0.3326 / 0.2318 | 0.3337 / 0.2517 | 42.25% |
| KIT v2 | 45 / 767 | 2.0205 / 2.0369 | 0.9183 / 0.9134 | 0.6950 / 0.6193 | 0.6925 / 0.6172 | 99.00% |
| Patrizi 4C | 6 / 2400 | 0.1235 / 0.1385 | 0.0326 / 0.0254 | 0.0336 / 0.0264 | 0.0318 / 0.0248 | 25.17% |

The tree wins on NASA. The network alone gives the lowest errors on both Oxford targets. On KIT the selected mixture puts nearly all weight on the network. On CALCE the blend trades lower RMSE for higher MAPE relative to the tree. Each dataset has its own current integration rule and reference capacity. Averaging the rows would mix different targets. The two Oxford rows use the same cells.

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```bash
python -m experiments.charge_transfer.score
python -m pytest -q experiments/charge_transfer
```

```bash
python -m experiments.charge_transfer.prepare --out source --calce raw/calce --logs raw/kit_30s --events raw/cell_eocv2.zip
python -m experiments.charge_transfer.extract --source source --logs raw/kit_30s --out trial
python -m experiments.charge_transfer.run --folder trial --stage validate
python -m experiments.charge_transfer.run --folder trial --stage predict
python -m experiments.charge_transfer.score --folder trial --results trial/results
```

## Files and provenance

- [`../../soh/online/estimators.py`](../../soh/online/estimators.py)
- [`results/summary.csv`](results/summary.csv)
- [`results/plans.json`](results/plans.json)
- [`results/cell_errors.csv`](results/cell_errors.csv)
- [`../../soh/online/features.py`](../../soh/online/features.py)
- [`../../soh/online/selection.py`](../../soh/online/selection.py)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/charge_transfer/README.md)
