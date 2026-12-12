# XJTU | The original charge-curve ensemble

Estimate SoH after the first charge stage using the raw XJTU measurements matched to Wang's reference labels. The test cells stay separate from the 42 development cells. Per-cell history uses only the observations available through the current charge.

1. Extract charge features from the raw archive. Verify record alignment before fitting.
2. Generate 17,559 development predictions for cells excluded from their corresponding training folds.
3. Search nonnegative weights in 0.01 increments over at most three components. Minimize average cell RMSE. Store the chosen epoch, weights, five random seeds and code hashes before test inference.
4. Predict held-out histories and score within each cell. Average cells within regime, take the median over seeds and average the six regimes.

Validation assigned 58% to the history correction, 25% to the profile correction and 17% to BalanceNetwork at epoch 240. This produced 0.1711 / 0.1202. The [expanded comparison](../benchmark26/README.md) checks adding sequence models. For a replay of stored results run `python -m recharge frontier` from the repository root.

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

```bash
python -m experiments.xjtu_frontier.run_charge extract --archive "Battery Dataset.zip"
python -m experiments.xjtu_frontier.run_charge validate --out runs/charge_refit
python -m experiments.xjtu_frontier.run_charge predict --out runs/charge_refit
python -m experiments.xjtu_frontier.run_charge score --out runs/charge_refit
```

## Files and provenance

- [`../xjtu_balance/results/plan.json`](../xjtu_balance/results/plan.json)
- [`../xjtu_balance/results/validation.csv.gz`](../xjtu_balance/results/validation.csv.gz)
- [`../xjtu_transfer_boost/results/test.csv.gz`](../xjtu_transfer_boost/results/test.csv.gz)
- [`../../soh/online/charge.py`](../../soh/online/charge.py)
- [`../../soh/online/features.py`](../../soh/online/features.py)
- [`charge_results/alignment.csv.gz`](charge_results/alignment.csv.gz)
- [`../../soh/online/estimators.py`](../../soh/online/estimators.py)
- [`../../soh/online/selection.py`](../../soh/online/selection.py)
- [`charge_results/plan.json`](charge_results/plan.json)
- [`charge_results/summary.csv`](charge_results/summary.csv)
- [`charge_results/cells.csv`](charge_results/cells.csv)
- [`charge_results/chargegate.csv`](charge_results/chargegate.csv)
- [`charge_results/comparison.csv`](charge_results/comparison.csv)
- [`charge_results/intervals.csv`](charge_results/intervals.csv)
- [`stack.py`](stack.py)
- [`experiment.py`](experiment.py)
- [`results/plan.json`](results/plan.json)
- [`../xjtu_stream/README.md`](../xjtu_stream/README.md)
- [`LITERATURE.md`](LITERATURE.md)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_frontier/README.md)
