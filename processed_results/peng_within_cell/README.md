# Within-cell and between-cell regression

We projected 81 history descriptors onto up to 20 training-set principal components. The loss separates deviations around each training cell mean from differences between cell means. A new cell receives an intercept estimated on the training set.

None of the tested linear or quadratic variants improved both pooled validation metrics. All eleven groups retained the reference blend, with test errors of 0.8367 / 0.7489.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[comparison.csv](comparison.csv) · [validation_summary.csv](validation_summary.csv) · [validation.csv](validation.csv) · [test_cells.csv](test_cells.csv) · [plans.json](plans.json)

## Reproduction

[peng_robust_boost.py](../../benchmarks/peng_robust_boost.py) · [Setup and commands](../../benchmarks/README.md)

Run from the repository root after preparing the input files.

```bash
python -m benchmarks.peng_robust_boost --artifacts artifacts --family within --stage select
python -m benchmarks.peng_robust_boost --artifacts artifacts --family within --stage score
```

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_within_cell/README.md)
