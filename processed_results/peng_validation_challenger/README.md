# Validation gains on five difficult groups

Earlier test comparisons identified five groups for additional training. Within this experiment the three cell folds, contexts, scaling and weight search were confined to development data.

On XJTU-2C validation RMSE improved from 0.3802 to 0.3572, yet test RMSE increased from 1.029 to 1.093 and MAPE from 0.894 to 0.949. The earlier test-based choice of groups makes this an exploratory study.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[all_groups.csv](all_groups.csv) · [test_by_seed.csv](test_by_seed.csv) · [validation.csv](validation.csv)

## Reproduction

[peng_validation_challenger.py](../../benchmarks/peng_validation_challenger.py) · [Setup and commands](../../benchmarks/README.md)

Run from the repository root after preparing the input files.

```bash
python -m benchmarks.peng_validation_challenger --artifacts /path/to/artifacts --output runs/peng_validation_challenger
```

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_validation_challenger/README.md)
