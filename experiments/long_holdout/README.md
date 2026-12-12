# CALCE CX2 | Long histories under constant discharge

The [CALCE archive](https://calce.umd.edu/battery-data) contains eight 1.35 Ah LiCoO₂ CX2 cells in the 0.5C and 1C groups. Train on six cells. Hold out CX2_35 and CX2_38, predicting 3,775 charges and scoring 1,797 and 1,949 respectively. A charge without a valid subsequent discharge stays in the prediction history. No threshold on discharge capacity determines eligibility.

The validation search over correction models chose BalanceNetwork alone at epoch 240. Direct CatBoost was a separate control and had the best single-model validation RMSE. On the two test cells BalanceNetwork scored 1.0203 / 1.3200 versus 3.4390 / 4.8283 for direct CatBoost. Most of the gain came from CX2_38.

The validation data contain a 12.497 Ah discharge on CX2_16 and a 70,602-second gap on CX2_31. Both events dominate squared error for their respective cells. This limits conclusions from model selection on six cells. For high loads and varying temperatures see the [session analysis](../benchmark26/README.md).

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```bash
python -m experiments.long_holdout.score
python -m pytest -q experiments/long_holdout
```

```bash
python -m pip install python-calamine==0.5.4
python -m experiments.long_holdout.source --data runs/cx2_data
python -m experiments.long_holdout.prepare --data runs/cx2_data
python -m experiments.long_holdout.audit --data runs/cx2_data
python -m experiments.long_holdout.fit validate --data runs/cx2_data
python -m experiments.long_holdout.lock --data runs/cx2_data
python -m experiments.long_holdout.fit predict --data runs/cx2_data
python -m experiments.long_holdout.score --data runs/cx2_data --out runs/cx2
python -m experiments.long_holdout.diagnostics --out runs/cx2
```

```bash
python -m experiments.long_holdout.transfer score
python -m experiments.long_holdout.transfer all --data runs/cx2_data --xjtu Data/cache/frontier --out runs/cx2_transfer
python -m experiments.long_holdout.figure
```

## Files and provenance

- [`../charge_transfer/README.md`](../charge_transfer/README.md)
- [`protocol.json`](protocol.json)
- [`results/plan.json`](results/plan.json)
- [`results/summary.csv`](results/summary.csv)
- [`results/by_seed.csv`](results/by_seed.csv)
- [`results/blocks.csv`](results/blocks.csv)
- [`results/cx2.png`](results/cx2.png)
- [`transfer.py`](transfer.py)
- [`../xjtu_frontier/charge_results/plan.json`](../xjtu_frontier/charge_results/plan.json)
- [`transfer_results/summary.csv`](transfer_results/summary.csv)
- [`signals.py`](signals.py)
- [`../../soh/online/estimators.py`](../../soh/online/estimators.py)
- [`lock.py`](lock.py)
- [`results/counter.csv`](results/counter.csv)
- [`results/validation_cells.csv`](results/validation_cells.csv)
- [`results/repeats.csv`](results/repeats.csv)
- [`results/predictions.csv.gz`](results/predictions.csv.gz)
- [`sources.json`](sources.json)
- [`../xjtu_frontier/README.md`](../xjtu_frontier/README.md)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/long_holdout/README.md)
