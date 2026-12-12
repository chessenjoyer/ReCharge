# BatteryPHM-ZJU | Six held-out cells

How well does a completed charge predict the capacity delivered on the following discharge? [Wu et al.](https://github.com/BatteryPHM-ZJU/SOH-estimation/tree/ddc3085eeb3fff91d985910b9d3aa5fd48389a5c) released ten charges per 1.25 Ah NCM-18650 cell at 25 °C. Fit on 18 cells and reserve six. The test set contains 20 CC, 20 RC and 18 DST charge–discharge pairs.

| Training | CC | RC | DST | All 58 pairs | From charge 2, 52 pairs |
|---|---:|---:|---:|---:|---:|
| XJTU only | 8.0077 / 3.3681 | 2.8161 / 2.8707 | 2.8857 / 3.1283 | 4.5698 / 3.1400 | 2.0813 / 2.1610 |
| 18 ZJU cells | 0.4886 / 0.2054 | 0.6932 / 0.6185 | 0.2408 / 0.2120 | 0.4742 / 0.3431 | 0.3327 / 0.2922 |

The locally fitted mixture scores 0.4742 / 0.3431. Direct transfer of a model trained on XJTU scores 4.5698 / 3.1400. Excluding the first charge improves both, but changes the population to 52 pairs. With ten charges per cell, this comparison says little about long-term drift.

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```bash
python -m experiments.external_holdout.run download --data runs/zju_raw
python -m experiments.external_holdout.run all --data runs/zju_raw --out runs/zju
python -m experiments.external_holdout.single --out runs/zju
python -m pytest -q experiments/external_holdout
```

```bash
python -m experiments.external_holdout.transfer all --xjtu Data/cache/frontier --data runs/zju_raw --out runs/zju_transfer
```

## Files and provenance

- [`zju.py`](zju.py)
- [`results/plan.json`](results/plan.json)
- [`results/single_plan.json`](results/single_plan.json)
- [`results/single.csv`](results/single.csv)
- [`results/summary.csv`](results/summary.csv)
- [`results/cells.csv`](results/cells.csv)
- [`results/by_seed.csv`](results/by_seed.csv)
- [`results/validation.csv`](results/validation.csv)
- [`../xjtu_frontier/charge_results/plan.json`](../xjtu_frontier/charge_results/plan.json)
- [`transfer_results/plan.json`](transfer_results/plan.json)
- [`transfer_results/summary.csv`](transfer_results/summary.csv)
- [`transfer_results/cells.csv`](transfer_results/cells.csv)
- [`transfer_results/by_seed.csv`](transfer_results/by_seed.csv)
- [`sources.json`](sources.json)
- [`../xjtu_frontier/run_charge.py`](../xjtu_frontier/run_charge.py)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/external_holdout/README.md)
