# XJTU | Which PINN4SOH loss terms help?

Keep the network, adjacent pairs and initialization matched. Compare observation loss alone with a learned dynamics residual, a direction penalty and both. The direction term penalizes opposite signs in the predicted and observed changes. It permits temporary capacity recovery. The Wang component retains a fixed 14% weight in the ensemble.

## Outer validation over 42 development cells

| Loss | Wang RMSE | Wang MAPE | Blend RMSE | Blend MAPE |
|---|---:|---:|---:|---:|
| Observations | 5.1111 | 4.3254 | 1.3802 | 1.1515 |
| Observations + dynamics | 3.1025 | 2.7521 | 1.2292 | 1.0207 |
| Observations + direction | 4.8646 | 4.0810 | 1.3721 | 1.1456 |
| Observations + both | 3.0970 | 2.6978 | 1.2183 | 1.0092 |

The dynamics residual accounts for most of the reduction in standalone error. One fold drives much of the apparent ensemble gain. When training length is matched, the two penalties reduce ensemble RMSE by 0.0087 points at epoch 30 and increase it by 0.0016 at epoch 60.

## Held-out cells

| Loss | Wang RMSE | Wang MAPE | Blend RMSE | Blend MAPE |
|---|---:|---:|---:|---:|
| Observations | 2.7323 | 2.4393 | 0.8038 | 0.6470 |
| Observations + dynamics | 2.5807 | 2.3294 | 0.7875 | 0.6302 |
| Observations + direction | 2.8625 | 2.5996 | 0.8030 | 0.6423 |
| Observations + both | 2.2791 | 1.9796 | 0.7807 | 0.6285 |

The paired standalone difference is −0.564 points, with a 95% interval from −0.685 to −0.449. In the fixed ensemble the difference is −0.004, with an interval from −0.041 to +0.032. A single network's improvement need not survive averaging. The paired statistic uses within-cell medians over matched initializations and can differ from subtracting aggregate scores.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```powershell
python -m pip install -c constraints-replay.txt -e ".[plots]"
python -m dataloader.prepare_sources --xjtu-refit artifacts
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m experiments.xjtu_wang_loss_ablation.run --artifacts artifacts --output runs/wang-ablation
python -B -m experiments.xjtu_wang_loss_ablation.score --output runs/wang-ablation
python -B -m experiments.xjtu_wang_loss_ablation.fixed_epochs --artifacts artifacts --output runs/wang-ablation
```

## Files and provenance

- [`plan.json`](plan.json)
- [`results/fixed_epochs/summary.csv`](results/fixed_epochs/summary.csv)
- [`results/by_cell.csv`](results/by_cell.csv)
- [`../xjtu_partial_charge/results/target_audit.csv`](../xjtu_partial_charge/results/target_audit.csv)
- [`results/paired_intervals.csv`](results/paired_intervals.csv)
- [`results/fit_audit.csv`](results/fit_audit.csv)
- [`results/wang_loss_by_fold.png`](results/wang_loss_by_fold.png)
- [`plan_fixed_epochs.json`](plan_fixed_epochs.json)
- [`results/fixed_epochs/fit_audit.csv`](results/fixed_epochs/fit_audit.csv)
- [`results/fixed_epochs/by_fold.csv`](results/fixed_epochs/by_fold.csv)
- [`results/fixed_epochs/by_cell.csv`](results/fixed_epochs/by_cell.csv)
- [`results/fixed_epochs/predictions_oof.csv.gz`](results/fixed_epochs/predictions_oof.csv.gz)
- [`results/summary.csv`](results/summary.csv)
- [`results/predictions_test.csv.gz`](results/predictions_test.csv.gz)
- [`results/paired_by_cell.csv`](results/paired_by_cell.csv)
- [`../xjtu_pooled_physics/paper_models.py`](../xjtu_pooled_physics/paper_models.py)
- [`../xjtu_capacity/results/selection.json`](../xjtu_capacity/results/selection.json)
- [`results/release_by_group.csv`](results/release_by_group.csv)
- [`results/release_summary.csv`](results/release_summary.csv)
- [`../../dataloader/README.md`](../../dataloader/README.md)
- [`run.py`](run.py)
- [`score.py`](score.py)
- [`plot_folds.py`](plot_folds.py)
- [`fixed_epochs.py`](fixed_epochs.py)
- [`results/predictions_oof.csv.gz`](results/predictions_oof.csv.gz)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_wang_loss_ablation/README.md)
