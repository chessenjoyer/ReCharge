# CALCE CS2 | Leave-one-cell-out comparison

Can the XJTU approach estimate SoH on a different cell family after local refitting? Four 1.1 Ah LiCoO₂ cells provide 3,937 charge histories and 3,911 usable discharge labels. Each method sees 72 charge and history features with no temperature channel. See [input construction](INPUTS.md) and [source adaptations](SOURCES.md).

## Split and selection

Hold out one cell. For each of the other three cells in turn, use two to fit and one to validate. Choose checkpoints and blend weights by mean validation cell RMSE with seed 42. Refit on the three development cells and predict the outer cell. Repeat the four folds for seeds 0–4. Report the median of the five means over four test cells. The same cell never contributes to fitting and testing within an outer fold.

Check nine networks at ten-epoch intervals up to 200 epochs, and BalanceNetwork at epochs 60, 120 and 240. Search mixtures of up to three components with nonnegative weights in 0.01 increments summing to one. The inner scores are used for selection and can be optimistic.

## Results across the four held-out cells

Each pair is **RMSE in SoH percentage points / MAPE in percent**. Validation averages the four inner results. “Validation single” selects one model within each fold. “XJTU recipe” transfers the selected components and weights with local training. The pair-based alternatives restrict the available training examples. The earlier [transfer study](../charge_transfer/README.md) used 73 features, a different CatBoost configuration and one run.

| Method | Validation | Test |
| --- | --- | --- |
| Integrated charge | 5.0735 / 2.5435 | 5.0735 / 2.5435 |
| Scaled charge | 4.8959 / 1.4227 | 4.8956 / 1.4202 |
| Ridge | 2.1072 / 1.4558 | 1.1453 / 1.3057 |
| Direct CatBoost | 1.6712 / 2.2140 | 1.1138 / 1.4043 |
| History CatBoost | 0.8026 / 0.6559 | 0.7230 / 0.6133 |
| Profile CatBoost | 0.7757 / 0.5887 | 0.6611 / 0.5205 |
| Selected BalanceNetwork | 1.8700 / 1.1825 | 1.3016 / 0.9635 |
| CCT-Net | 1.4769 / 1.9681 | 1.0278 / 1.2013 |
| CNN–Transformer | 1.8049 / 2.4166 | 1.3380 / 1.6247 |
| SE-CNN-LSTM | 1.4072 / 1.5881 | 1.0797 / 1.1363 |
| GRU | 1.5100 / 1.9713 | 1.2558 / 1.4243 |
| SC-PINN | 1.5378 / 1.9264 | 1.2210 / 1.4311 |
| PINN4SOH | 3.0871 / 4.4872 | 3.2207 / 4.8565 |
| PIKAN_opt | 1.0930 / 1.5265 | 0.8249 / 1.0905 |
| PGKAN | 1.2611 / 1.7847 | 0.8633 / 1.0997 |
| IAW-PI-EKAN | 1.9060 / 2.2015 | 1.2445 / 1.4466 |
| BalanceNetwork at 240 | 1.9483 / 1.2053 | 1.2576 / 0.9609 |
| Validation single | 0.7535 / 0.5977 | 0.6764 / 0.5378 |
| XJTU recipe | 0.7705 / 0.8009 | 0.6220 / 0.6532 |
| Original ReCharge | 0.6690 / 0.5813 | 0.5745 / 0.5272 |
| ReCharge on pairs | 0.7300 / 0.6256 | 0.6392 / 0.5310 |
| Expanded ReCharge | 0.6527 / 0.6100 | 0.5736 / 0.5422 |
| Expanded + paired networks | 0.6481 / 0.6410 | 0.5932 / 0.5698 |

### Expanded ensemble selected inside each fold

| Test cell | Validation single | History | Profile | Network | Test blend |
|---|---|---:|---:|---|---:|
| CS2_35 | Profile | 40% | 46% | CCT-Net 14% | 0.5868 / 0.4004 |
| CS2_36 | Profile | 41% | 54% | SE-CNN-LSTM 5% | 0.6320 / 0.8606 |
| CS2_37 | History | 60% | 36% | SE-CNN-LSTM 4% | 0.6312 / 0.5015 |
| CS2_38 | Profile | 37% | 48% | CCT-Net 15% | 0.4405 / 0.3953 |

Adding a neural component changed RMSE from 0.5745 to 0.5736 but raised MAPE from 0.5272% to 0.5422%. The single profile tree gave the lowest test MAPE, 0.5205%. With four cells and prior exploration of this dataset, the small difference in ensemble RMSE cannot establish a dependable advantage.

### Error concentration

Only 26 scored observations followed a missing reference label, about 0.66% of the sample. Their MAE was 2.91 percentage points versus 0.28 for the remaining rows. They account for 40.4% of pooled squared error by the five-seed median for the expanded ensemble. This retrospective association does not establish a causal effect.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

### Check the saved results

```bash
python -m pip install -c constraints-replay.txt -e ".[test,ncm,plots]" python-calamine==0.5.4
python -m experiments.cs2_benchmark.compare
python -m pytest -q experiments/cs2_benchmark
```

### Rebuild inputs from the workbooks and check scores

```bash
python -m experiments.cs2_benchmark.prepare --check-meters
python -m experiments.cs2_benchmark.compare --data runs/cs2_data
python -m experiments.cs2_benchmark.figures
```

### Refit all methods after preparing the sources

```bash
python -m experiments.cs2_benchmark.refit --out runs/cs2_refit
```

## Files and provenance

- [`protocol.json`](protocol.json)
- [`results/summary.csv`](results/summary.csv)
- [`../benchmark26/README.md`](../benchmark26/README.md)
- [`../charge_transfer/README.md`](../charge_transfer/README.md)
- [`../benchmark26/results/selection.json`](../benchmark26/results/selection.json)
- [`results/comparison.png`](results/comparison.png)
- [`results/choices.json`](results/choices.json)
- [`results/validation.csv`](results/validation.csv)
- [`results/scores.csv`](results/scores.csv)
- [`results/by_cell.csv`](results/by_cell.csv)
- [`results/by_seed.csv`](results/by_seed.csv)
- [`../../soh/online/selection.py`](../../soh/online/selection.py)
- [`compare.py`](compare.py)
- [`results/gaps.png`](results/gaps.png)
- [`results/gaps.csv`](results/gaps.csv)
- [`results/gap_totals.csv`](results/gap_totals.csv)
- [`results/tails.csv`](results/tails.csv)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/cs2_benchmark/README.md)
