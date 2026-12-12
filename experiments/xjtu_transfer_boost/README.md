# XJTU | Direct boosting or a correction to a regime profile?

Pool development cells across known regimes. Compare a baseline CatBoost, a direct SoH estimator and a residual fit around a reference profile. Choose the configuration using development cells only.

| Regime | Baseline CatBoost | Direct | Profile correction |
|---|---:|---:|---:|
| 2C | 1.0488 / 0.7759 | 0.7293 / 0.5458 | **0.4624 / 0.3529** |
| 3C | 1.6279 / 1.2672 | **1.5649 / 1.1941** | 1.8515 / 1.5325 |
| R2.5 | 1.4025 / **0.9941** | **1.3769** / 1.0329 | 2.2754 / 1.5501 |
| R3 | 1.1526 / 0.8464 | **0.8805 / 0.6458** | 1.4376 / 0.9924 |
| RW | **1.3065 / 0.9172** | 1.4406 / 1.0007 | 1.4305 / 1.0222 |
| satellite | 2.4522 / 2.1007 | **1.8955 / 1.4914** | 2.2904 / 1.6213 |
| Mean | 1.4984 / 1.1503 | **1.3146 / 0.9851** | 1.6246 / 1.1786 |

Direct prediction reduces validation RMSE from 1.4984 to 1.3146. The residual strategy increases it to 1.6246. The result supports direct fitting for the [stream evaluation](../xjtu_stream/README.md), where held-out cells provide a separate check.

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```bash
python -m experiments.xjtu_transfer_boost.experiment --stage select --artifacts ../artifacts
python -m experiments.xjtu_transfer_boost.experiment --stage refit --artifacts ../artifacts
python -m experiments.xjtu_transfer_boost.audit_online --artifacts ../artifacts --seed 0
python -m pytest -q experiments/xjtu_transfer_boost
```

## Files and provenance

- [`../xjtu_pooled/protocol.py`](../xjtu_pooled/protocol.py)
- [`../xjtu_pooled/run.py`](../xjtu_pooled/run.py)
- [`results/plan.json`](results/plan.json)
- [`results/oof_scores.csv`](results/oof_scores.csv)
- [`results/validation.csv.gz`](results/validation.csv.gz)
- [`results/test.csv.gz`](results/test.csv.gz)
- [`audit_online.py`](audit_online.py)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_transfer_boost/README.md)
