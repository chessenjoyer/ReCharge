# XJTU | How early can a charge support a useful estimate?

Compare four observation windows on exactly 5,585 common records from 13 held-out cells. Record coverage and the target are defined in the [evaluation plan](PLAN.md). Duration varies with current, so an energy threshold does not imply a fixed waiting time.

| Charge | Median min | P10–P90 min | Categorical RMSE | Ridge RMSE | CatBoost RMSE | CatBoost MAE | CatBoost MAPE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.10 Ah | 1.51 | 1.01–1.51 | 4.337 | 3.563 | 2.155 | 1.599 | 1.737% |
| 0.25 Ah | 3.76 | 2.51–3.76 | 4.337 | 3.546 | 1.495 | 1.130 | 1.225% |
| 0.50 Ah | 7.51 | 5.01–7.51 | 4.337 | 3.071 | 1.311 | 1.009 | 1.090% |
| Full stage | 49.57 | 39.89–54.31 | 4.337 | 1.336 | 0.928 | 0.744 | 0.800% |

Calculate each error per cell before averaging the 13 cells. The categorical baseline predicts the mean of training cell means in the known regime. RMSE and MAE are in percentage points of SoH. The corresponding pooled CatBoost RMSE values over individual rows are 2.981, 2.117, 1.839 and 1.143.

## Test RMSE by regime

| Regime | Cells | 0.10 Ah | 0.25 Ah | 0.50 Ah | Full stage |
|---|---:|---:|---:|---:|---:|
| 2C | 2 | 1.397 | 0.902 | 0.785 | 0.463 |
| 3C | 3 | 0.837 | 0.655 | 0.825 | 0.677 |
| R2.5 | 2 | 3.286 | 1.714 | 1.112 | 0.665 |
| R3 | 2 | 2.874 | 2.096 | 1.477 | 1.461 |
| RW | 2 | 1.192 | 0.828 | 0.881 | 0.936 |
| satellite | 2 | 4.001 | 3.192 | 3.029 | 1.491 |

Extending the observation from 0.10 to 0.25 Ah lowers CatBoost RMSE on all 13 cells. The next extension helps eight. The full first stage has the lowest mean RMSE, 0.928 percentage points, but the median wait is 49.57 minutes. The results describe laboratory charge sequences under this feature definition.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```powershell
python -m pip install -c constraints-replay.txt -e ".[plots]"
python -m dataloader.prepare_sources --xjtu-refit artifacts
python experiments/xjtu_partial_charge/extract.py --archive "Data/raw/Battery Dataset.zip"
python experiments/xjtu_partial_charge/prepare.py --artifacts artifacts
python experiments/xjtu_partial_charge/score.py
python experiments/xjtu_partial_charge/check_prefix.py --archive "Data/raw/Battery Dataset.zip"
python -m experiments.xjtu_partial_charge.check_reader --archive "Data/raw/Battery Dataset.zip"
python -m experiments.xjtu_partial_charge.plot_windows
```

## Files and provenance

- [`results/metrics.csv`](results/metrics.csv)
- [`results/by_cell.csv`](results/by_cell.csv)
- [`results/partial_charge_windows.png`](results/partial_charge_windows.png)
- [`results/alignment.csv.gz`](results/alignment.csv.gz)
- [`results/b1_mapping_comparison.json`](results/b1_mapping_comparison.json)
- [`results/coverage.csv`](results/coverage.csv)
- [`results/raw_end_reasons.csv`](results/raw_end_reasons.csv)
- [`results/prefix_invariance.csv`](results/prefix_invariance.csv)
- [`results/target_audit.csv`](results/target_audit.csv)
- [`results/run_spec.json`](results/run_spec.json)
- [`results/roster.csv`](results/roster.csv)
- [`../../dataloader/README.md`](../../dataloader/README.md)
- [`results/mat_reader_check.csv`](results/mat_reader_check.csv)
- [`results/predictions.csv.gz`](results/predictions.csv.gz)
- [`results/source_manifest.json`](results/source_manifest.json)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_partial_charge/README.md)
