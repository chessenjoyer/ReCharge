# XJTU | Online estimation with and without a regime label

The separate estimators train on 2,048 labeled records per regime and 1,191 in RW. Both the network and CatBoost use the same selected observations. Earlier observable signals between labels remain available. Sample hashes were checked across 18 development folds and 30 final fits.

| Regime | Pooled, hidden | Pooled, known | Separate, capped | CatBoost in separate mixture | Peng RMSE |
|---|---:|---:|---:|---:|---:|
| 2C | 0.9023 / 0.7730 | 1.0683 / 0.9679 | 1.0564 / 0.8688 | 35% | 0.830 |
| 3C | 1.1248 / 0.9622 | 1.0757 / 0.9894 | 0.9082 / 0.8376 | 22% | 0.780 |
| R2.5 | 0.8676 / 0.7593 | 0.6342 / 0.4973 | 0.8431 / 0.6835 | 39% | 0.841 |
| R3 | 0.7583 / 0.6328 | 0.4258 / 0.3705 | 0.6354 / 0.5227 | 2% | 1.177 |
| RW | 0.7475 / 0.5774 | 0.7611 / 0.5643 | 0.4991 / 0.4379 | 68% | 0.607 |
| satellite | 0.7649 / 0.6414 | 0.6209 / 0.5047 | 0.9083 / 0.7363 | 63% | 0.926 |
| **Mean** | **0.8609 / 0.7244** | **0.7643 / 0.6490** | **0.8084 / 0.6811** | — | **0.8602** |

When the regime is known, validation chooses four networks at 23% each and CatBoost at 8% in the common model. Relative to the earlier five-component score of 0.7842 / 0.6310, RMSE drops 2.53% but MAPE rises 2.86%. The paired RMSE difference against pooled CatBoost is −0.0340 points, with an interval of −0.1652 to +0.1062. An advantage over trees remains uncertain.

When no regime label is available, the pooled hidden-regime column is the relevant one. The [paper comparison](BENCHMARKS.md) explains why published RMSE alone cannot establish deployment performance.

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```bash
python -m experiments.xjtu_transfer_boost.experiment --stage select --artifacts ../artifacts
python -m experiments.xjtu_transfer_boost.experiment --stage refit --artifacts ../artifacts
python -m experiments.xjtu_separate_boost.experiment --artifacts ../artifacts
python -m experiments.xjtu_separate_curve.experiment --artifacts ../artifacts
python -m experiments.xjtu_stream.run --stage select --artifacts ../artifacts
python -m experiments.xjtu_stream.evaluate --stage select
python -m experiments.xjtu_stream.run --stage score --artifacts ../artifacts
python -m recharge online
```

## Files and provenance

- [`results/comparison.csv`](results/comparison.csv)
- [`results/matched.csv`](results/matched.csv)
- [`results/test_cells.csv`](results/test_cells.csv)
- [`results/uncertainty.csv`](results/uncertainty.csv)
- [`../xjtu_separate_curve/README.md`](../xjtu_separate_curve/README.md)
- [`../xjtu_separate_boost/README.md`](../xjtu_separate_boost/README.md)
- [`run.py`](run.py)
- [`../xjtu_partial_charge/results/target_audit.csv`](../xjtu_partial_charge/results/target_audit.csv)
- [`model.py`](model.py)
- [`test_stream.py`](test_stream.py)
- [`../xjtu_transfer_pinn/experiment.py`](../xjtu_transfer_pinn/experiment.py)
- [`../xjtu_frontier/LITERATURE.md`](../xjtu_frontier/LITERATURE.md)
- [`results/trials.csv`](results/trials.csv)
- [`evaluate.py`](evaluate.py)
- [`matched.py`](matched.py)
- [`results/selection.json`](results/selection.json)
- [`results/postprocessing.json`](results/postprocessing.json)
- [`results/matched_plan.json`](results/matched_plan.json)
- [`test_replay.py`](test_replay.py)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_stream/README.md)
