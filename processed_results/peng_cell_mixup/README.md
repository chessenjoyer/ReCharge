# Cross-cell augmentation at similar SoH

Within each training context we mixed observations from different cells with similar labeled SoH. Synthetic rows received 70% of the original weight before normalization. Four groups selected after prior test comparisons were explored and the other seven served as replay checks.

HistGB improved both validation errors in three of four groups. On XJTU-RW its errors fell from 1.4468 / 0.9608 to 1.2328 / 0.7582. The existing blend still scored 0.7151 / 0.5488 on the same validation rows.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[comparison.csv](comparison.csv) · [validation_summary.csv](validation_summary.csv) · [validation.csv](validation.csv) · [test_cells.csv](test_cells.csv) · [plans.json](plans.json)

## Reproduction

[peng_robust_boost.py](../../benchmarks/peng_robust_boost.py) · [Setup and commands](../../benchmarks/README.md)

Run from the repository root after preparing the input files.

```bash
python -m benchmarks.peng_robust_boost --family mixup --artifacts artifacts --stage select
python -m benchmarks.peng_robust_boost --family mixup --artifacts artifacts --stage score
```

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_cell_mixup/README.md)
