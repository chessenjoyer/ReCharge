# Similarity weighting across six Peng groups

The replay covers 45 cells and 23,034 observations. We reproduced the baseline scores for all 30 group–seed combinations, then tested similarity weights and equal weighting of training cells. The scaler uses training contexts only.

For XJTU-2C the original blend, similarity variant and equal-cell variant each scored 1.084 / 0.977. These six groups were chosen after examining previous outcomes. See the [cycle-level analysis](xjtu_2c/README.md).

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[extended_comparison.csv](extended_comparison.csv) · [extended_validation.csv](extended_validation.csv) · [kernel_comparison.csv](kernel_comparison.csv) · [extended_by_seed.csv](extended_by_seed.csv)

## Reproduction

[peng_online_challenge.py](../../benchmarks/peng_online_challenge.py) · [Setup and commands](../../benchmarks/README.md)

Run from the repository root after preparing the input files.

```bash
python -m benchmarks.peng_online_challenge --grid extended --author artifacts/article_sources/peng_srl_soh --data artifacts/article_sources/wang_pinn4soh_full/data --base artifacts/full_run/peng --tabm artifacts/full_run/tabm --output artifacts/challenge_extended
```

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_online_challenge/README.md)
