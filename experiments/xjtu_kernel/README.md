# XJTU | Kernel ridge regression without regime labels

The estimator combines an age trend with a similarity correction. It compares current voltage, current and charge-duration behavior with training records. The operating regime is hidden. A new cell supplies its own observed prefix, with no discharge labels.

A logarithmic relative-variation transform, smoothing parameter 31, kernel width 1 and regularization 0.01 minimize the sum of mean validation RMSE and MAPE over the six regimes. The resulting validation score is 1.2408 / 0.9432. Errors pool held-out rows within a regime. This score measures selection performance. For a test with additional inputs see [the charge-balance study](../xjtu_balance/README.md).

```text
K(x, z) = 1 + √t √s + t s + exp(−‖x − z‖² / h)
ŷ(x) = 0.96 + K(x, X) [K(X, X) + λ I]⁻¹ (y − 0.96)
```

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```bash
python -m experiments.xjtu_kernel.experiment --stage select --artifacts ../artifacts
python -m pytest -q experiments/xjtu_kernel
python -m experiments.xjtu_kernel.experiment --stage score --artifacts ../artifacts
```

## Files and provenance

- [`model.py`](model.py)
- [`results/trials.csv`](results/trials.csv)
- [`results/selection.json`](results/selection.json)
- [`experiment.py`](experiment.py)
- [`results/validation.csv.gz`](results/validation.csv.gz)
- [`test_kernel.py`](test_kernel.py)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_kernel/README.md)
