# Charge allocation across constant-current and constant-voltage phases

We evaluated spline and boosting models with features describing the constant-voltage tail. The spline baseline had mean validation errors of 1.6719 / 1.3727. Adding decay features yielded 1.7058 / 1.4090.

All 11 groups retained their original ensembles. The pooled validation score over 242,435 cycles was 1.3783 / 0.8069. The equal-group test score was 0.8367 / 0.7489 on 82 cells. These aggregation rules differ.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[comparison.csv](comparison.csv) · [validation_summary.csv](validation_summary.csv) · [validation.csv](validation.csv) · [test_cells.csv](test_cells.csv) · [plans.json](plans.json)

## Reproduction

[peng_charge_partition.py](../../benchmarks/peng_charge_partition.py) · [Setup and commands](../../benchmarks/README.md)

Run from the repository root after preparing the input files.

```bash
python -m benchmarks.peng_charge_partition --artifacts artifacts --stage select
python -m benchmarks.peng_charge_partition --artifacts artifacts --stage score
```

## Sources

- [10.1038/s41467-024-48779-z](https://doi.org/10.1038/s41467-024-48779-z)
- [10.1016/j.est.2026.122619](https://doi.org/10.1016/j.est.2026.122619)
- [www.mdpi.com](https://www.mdpi.com/2313-0105/12/11/442)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_charge_partition/README.md)
