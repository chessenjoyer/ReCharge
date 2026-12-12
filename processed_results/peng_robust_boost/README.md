# Equal-cell weighting for additive boosting

The model fits piecewise linear functions to 81 Peng history features. Each of 220 iterations updates one function with step size 0.15. The experiment checks whether equal total weight per training cell improves transfer.

On 2C a 5% boost reduced validation error from 0.38795 / 0.30601 to 0.38788 / 0.30557. Paired risk was positive at 0.00686, so the change failed the stability criterion. The 11-group baseline remained 0.8367 / 0.7489.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[comparison.csv](comparison.csv) · [validation_summary.csv](validation_summary.csv) · [validation.csv](validation.csv) · [test_cells.csv](test_cells.csv) · [plans.json](plans.json)

## Reproduction

[peng_robust_boost.py](../../benchmarks/peng_robust_boost.py) · [Setup and commands](../../benchmarks/README.md)

Run from the repository root after preparing the input files.

```bash
python -m benchmarks.peng_robust_boost --artifacts artifacts --family shape --stage select
python -m benchmarks.peng_robust_boost --artifacts artifacts --family shape --stage score
```

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_robust_boost/README.md)
