# XJTU | Pooling protocol

How does a known operating regime benefit from seeing cells in the other five regimes? Keep Peng's test cells fixed. Fit the same class of model separately by regime, jointly without revealing the regime, and jointly with the regime as an input. An unseen cell can belong to a regime represented in development.

| Regime | Development cells / cycles | Test cells / cycles | Test cell numbers |
|---|---:|---:|---|
| 2C | 6 / 2 219 | 2 / 750 | 4, 8 |
| 3C | 12 / 2 788 | 3 / 699 | 4, 8, 14 |
| R2.5 | 6 / 3 311 | 2 / 1 123 | 4, 8 |
| R3 | 6 / 3 367 | 2 / 1 208 | 4, 8 |
| RW | 6 / 1 191 | 2 / 344 | 4, 8 |
| Satellite | 6 / 4 683 | 2 / 1 463 | 4, 8 |
| **Total** | **42 / 17 559** | **13 / 5 587** | |

Compare CatBoost first. Repeat with HistGB, Ridge, MLP, their validation-selected ensemble and [TabPFN](TABPFN.md). Keep all observations of a cell in a single split and fit transformations on the training partition. Read the [held-out results](README.md) alongside the context sizes. A pooled model can see more labeled examples, so changing the scheme may change both diversity and training volume.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```bash
python -m experiments.xjtu_pooled.run --artifacts artifacts --stage select
python -m experiments.xjtu_pooled.run --artifacts artifacts --stage score
python -m experiments.xjtu_pooled.audit --artifacts artifacts --predictions experiments/xjtu_pooled/results/test_predictions.csv.gz
python -m experiments.xjtu_pooled.check_features --artifacts artifacts
python -m experiments.xjtu_pooled.paired
python -m experiments.xjtu_pooled.plot
python -m experiments.xjtu_pooled.fixed_budget --artifacts artifacts
```

```bash
python -m experiments.xjtu_pooled.tabpfn_probe --artifacts artifacts
python -m experiments.xjtu_pooled.paired --tabpfn
python -m experiments.xjtu_pooled.plot --tabpfn
python -m experiments.xjtu_pooled.add_to_release --artifacts artifacts
```

## Files and provenance

- [`results/plan.json`](results/plan.json)
- [`protocol.py`](protocol.py)
- [`run.py`](run.py)
- [`network.py`](network.py)
- [`add_to_release.py`](add_to_release.py)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_pooled/METHOD.md)
