# XJTU | Adding a local ExtraTrees model

For each known regime, compare the network and CatBoost mixture against adding ExtraTrees. ExtraTrees can estimate SoH directly or predict a residual around a Ridge reference. Choose its feature set and the blend weights on validation.

## Validation choices

| Regime | ExtraTrees | Network / CatBoost / ExtraTrees (%) | Pair | With ExtraTrees |
|---|---|---:|---:|---:|
| 2C | compact, residual | 23 / 0 / 77 | 0.5714 / 0.4668 | 0.4166 / 0.3172 |
| 3C | compact, residual | 63 / 0 / 37 | 1.1809 / 0.9120 | 1.1232 / 0.8766 |
| R2.5 | compact, direct | 57 / 20 / 23 | 1.5411 / 1.1007 | 1.5344 / 1.0958 |
| R3 | prefix, residual | 60 / 0 / 40 | 0.9656 / 0.7925 | 0.8245 / 0.7067 |
| RW | raw, residual | 9 / 37 / 54 | 1.1702 / 0.7838 | 0.9624 / 0.5815 |
| satellite | prefix, residual | 28 / 7 / 65 | 1.8433 / 1.5276 | 1.7965 / 1.3895 |
| Mean | — | — | 1.2121 / 0.9306 | 1.1096 / 0.8279 |

## Held-out results

| Regime | Network and CatBoost | With ExtraTrees | Peng RMSE |
|---|---:|---:|---:|
| 2C | 1.0564 / 0.8688 | 0.8463 / 0.6691 | **0.830** |
| 3C | 0.9082 / 0.8376 | 0.8715 / 0.8151 | **0.780** |
| R2.5 | 0.8431 / 0.6835 | 0.8658 / 0.6843 | **0.841** |
| R3 | 0.6354 / 0.5227 | **0.5806 / 0.4448** | 1.177 |
| RW | **0.4991 / 0.4379** | 0.5702 / 0.4928 | 0.607 |
| satellite | **0.9083 / 0.7363** | 0.9270 / 0.7523 | 0.926 |
| Mean | 0.8084 / 0.6811 | **0.7769 / 0.6431** | 0.8602 |

Average RMSE / MAPE moves from 0.8084 / 0.6811 to 0.7769 / 0.6431. The regime must be known to route a charge to a local estimator. The [hidden-regime comparison](../xjtu_stream/README.md) addresses deployment without this information.

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```bash
python -m experiments.xjtu_local.experiment --stage select --artifacts ../artifacts
python -m experiments.xjtu_local.blend --stage select
python -m pytest -q experiments/xjtu_local
```

```bash
python -m experiments.xjtu_local.experiment --stage score --artifacts ../artifacts
python -m experiments.xjtu_local.blend --stage score
```

## Files and provenance

- [`../xjtu_blind_boost/experiment.py`](../xjtu_blind_boost/experiment.py)
- [`results/contexts.csv`](results/contexts.csv)
- [`experiment.py`](experiment.py)
- [`../xjtu_blind_boost/README.md`](../xjtu_blind_boost/README.md)
- [`blend.py`](blend.py)
- [`results/trials.csv`](results/trials.csv)
- [`results/plan.json`](results/plan.json)
- [`results/weights.json`](results/weights.json)
- [`results/validation_metrics.csv`](results/validation_metrics.csv)
- [`results/refit_contexts.csv`](results/refit_contexts.csv)
- [`results/comparison.csv`](results/comparison.csv)
- [`results/intervals.csv`](results/intervals.csv)
- [`results/cells.csv`](results/cells.csv)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_local/README.md)
