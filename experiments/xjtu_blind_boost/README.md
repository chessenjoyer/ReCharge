# XJTU | CatBoost with the regime hidden

Can several history scales outperform an expanding prefix? We compare three feature sets at depths 4 and 6 with 150, 300, 500 or 750 trees. The selector adds validation RMSE and MAPE, so minimizing RMSE alone would give a different choice.

| Feature set | Depth | Trees | Validation RMSE / MAPE | Sum |
|---|---:|---:|---:|---:|
| prefix | 6 | 750 | 1.4295 / 1.0609 | **2.4904** |
| compact | 6 | 750 | 1.4122 / 1.1120 | 2.5242 |
| multiscale | 4 | 750 | 1.4279 / 1.1128 | 2.5407 |

The 82-feature prefix wins on the joint score. The compact model has lower validation RMSE. These are selection scores on development cells. The [stream comparison](../xjtu_stream/README.md) covers evaluation after selection.

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```bash
python -m experiments.xjtu_blind_boost.experiment --stage select --artifacts ../artifacts
python -m pytest -q experiments/xjtu_blind_boost
```

## Files and provenance

- [`../xjtu_pooled/protocol.py`](../xjtu_pooled/protocol.py)
- [`../xjtu_transfer_boost/experiment.py`](../xjtu_transfer_boost/experiment.py)
- [`results/trials.csv`](results/trials.csv)
- [`results/plan.json`](results/plan.json)
- [`results/validation.csv.gz`](results/validation.csv.gz)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_blind_boost/README.md)
