# Separating local regression from smoothing on XJTU-2C

We tested replacements and additions to two earlier blends on five groups selected after reviewing test scores. Component weights changed in one-percentage-point steps.

On XJTU-2C the baseline test score was 1.0428 / 0.8895. Smoothing alone yielded 1.0091 / 0.8377. Local partial least squares without smoothing yielded 1.1323 / 1.0065 despite lower validation RMSE. The exploratory design limits generalization.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[all_groups.csv](all_groups.csv) · [test_by_cell.csv](test_by_cell.csv) · [test_by_seed.csv](test_by_seed.csv) · [validation.csv](validation.csv)

## Reproduction

[peng_online_ablation.py](../../benchmarks/peng_online_ablation.py) · [Setup and commands](../../benchmarks/README.md)

Run from the repository root after preparing the input files.

```bash
python -m benchmarks.peng_online_ablation select --artifacts /path/to/artifacts --output runs/peng_online_ablation
python -m benchmarks.peng_online_ablation test --artifacts /path/to/artifacts --output runs/peng_online_ablation
```

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_online_ablation/README.md)
