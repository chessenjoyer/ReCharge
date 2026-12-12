# XJTU | Transfer to a regime absent during training

Exclude one entire regime at a time from the 42 development cells, covering 17,559 observations. This test asks how the model responds to an unseen load. The [hidden-label test](../xjtu_online/README.md) instead trains on examples of every regime.

| Omitted regime | Cells / records | CatBoost RMSE | MLP RMSE | PI-MLP RMSE | PI blend RMSE | PI blend MAPE |
|---|---:|---:|---:|---:|---:|---:|
| 2C | 6 / 2 219 | 1.4801 | 1.7158 | 1.8608 | 1.4904 | 1.2835 |
| 3C | 12 / 2 788 | 1.6170 | 5.9802 | 5.8499 | 1.6170 | 1.3799 |
| R2.5 | 6 / 3 311 | 1.5734 | 1.3430 | 1.3345 | 1.5734 | 1.3302 |
| R3 | 6 / 3 367 | 0.9888 | 1.1480 | 1.1442 | 0.9888 | 0.8166 |
| RW | 6 / 1 191 | 1.8953 | 2.8249 | 2.8934 | 1.8953 | 1.4644 |
| Satellite | 6 / 4 683 | 2.2075 | 2.9248 | 2.8809 | 2.2075 | 2.0789 |
| **Mean** | **42 / 17 559** | **1.6270** | **2.6561** | **2.6606** | **1.6287** | **1.3923** |

CatBoost scores 1.6270 percentage points of RMSE versus 4.0824 for a straight age trend. The PI-MLP adds a penalty encouraging non-increasing predictions over 16 cycles. Allowing it into the mixture raises mean RMSE from 1.6275 to 1.6287 and MAPE from 1.3909% to 1.3923%. The network beats the unconstrained MLP on RMSE in four regimes, yet the larger errors elsewhere offset those gains.

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```powershell
python -m pip install -c constraints-replay.txt -e .
python -m dataloader.prepare_sources --xjtu-refit artifacts
python -B -m experiments.xjtu_unseen_regime.run --artifacts artifacts --output runs/xjtu-unseen --stage all
python -B -m experiments.xjtu_unseen_regime.matched_control --artifacts artifacts --output runs/xjtu-unseen --stage all
python -B -m experiments.xjtu_unseen_regime.audit --artifacts artifacts --output runs/xjtu-unseen
```

## Files and provenance

- [`results/cell_seed.csv`](results/cell_seed.csv)
- [`results/mode_seed.csv`](results/mode_seed.csv)
- [`results/mode.csv`](results/mode.csv)
- [`results/macro.csv`](results/macro.csv)
- [`results/relative_to_controls.csv`](results/relative_to_controls.csv)
- [`results/catboost_regime_transfer.png`](results/catboost_regime_transfer.png)
- [`results/matched_control_plan.json`](results/matched_control_plan.json)
- [`results/matched_control_fits.csv`](results/matched_control_fits.csv)
- [`results/matched_control_cell.csv`](results/matched_control_cell.csv)
- [`results/matched_control_mode.csv`](results/matched_control_mode.csv)
- [`../xjtu_partial_charge/results/target_audit.csv`](../xjtu_partial_charge/results/target_audit.csv)
- [`../xjtu_pooled/results/plan.json`](../xjtu_pooled/results/plan.json)
- [`protocol.json`](protocol.json)
- [`../../soh/peng/data.py`](../../soh/peng/data.py)
- [`../xjtu_pooled/METHOD.md`](../xjtu_pooled/METHOD.md)
- [`models.py`](models.py)
- [`results/weights.json`](results/weights.json)
- [`results/outer_fits.json`](results/outer_fits.json)
- [`../../dataloader/README.md`](../../dataloader/README.md)
- [`audit.py`](audit.py)
- [`results/audit.json`](results/audit.json)
- [`results/inputs.json`](results/inputs.json)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_unseen_regime/README.md)
