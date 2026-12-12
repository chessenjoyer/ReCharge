# Selecting CNN ensemble weights on validation cells

For each group we join out-of-fold predictions by cell and row and verify matching targets. The two CNN–Transformers receive ten charge records with 16 descriptors each. The baseline uses the same search without the new networks.

SLSQP fits nonnegative weights summing to one. If more than five models remain, the search removes one at a time and refits the rest. The selected weights are rounded to whole percentages. Transfers of one percentage point are retained when the objective improves. The search also checks individual models, optional causal filtering and variation across cells. This greedy pruning cannot guarantee the best subset.

On R2.5 the selected blend used CNN–Transformer with CBAM (29%), plain CNN–Transformer (22%), TabPFN with history (21%), Transformer (16%) and spline regression (12%). It scored 0.6465 / 0.5077. Across all groups, adding CNNs changed pooled validation error from 1.3827 / 0.8112 to 1.3783 / 0.8069 and raised test error from 0.8254 / 0.7379 to 0.8367 / 0.7489.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Effect of admitting CNN candidates

| Group | Original | Refit without CNN | Refit with CNN |
|---|---:|---:|---:|
| XJTU-2C | 0.9971 / 0.8466 | 1.0201 / 0.8823 | 1.0201 / 0.8823 |
| XJTU-3C | 0.8527 / 0.6646 | 0.8527 / 0.6646 | 0.9856 / 0.8082 |
| XJTU-R2.5 | 0.8052 / 0.6591 | 0.8052 / 0.6591 | 0.6465 / 0.5077 |
| XJTU-R3 | 1.0410 / 0.9489 | 1.0410 / 0.9489 | 1.0410 / 0.9489 |
| XJTU-RW | 0.7165 / 0.6643 | 0.7165 / 0.6643 | 0.7165 / 0.6643 |
| XJTU-satellite | 0.7257 / 0.6100 | 0.7257 / 0.6100 | 0.8731 / 0.7380 |
| TJU-1 | 0.6781 / 0.6791 | 0.6781 / 0.6791 | 0.6781 / 0.6791 |
| TJU-2 | 0.3270 / 0.3451 | 0.3270 / 0.3451 | 0.3270 / 0.3451 |
| TJU-3 | 1.0982 / 1.2901 | 1.0982 / 1.2901 | 1.0982 / 1.2901 |
| HUST | 1.6433 / 1.2624 | 1.6433 / 1.2624 | 1.6433 / 1.2624 |
| MIT | 0.1714 / 0.1114 | 0.1714 / 0.1114 | 0.1744 / 0.1119 |

## Saved evidence

[by_group.csv](by_group.csv) · [by_group_validation.csv](by_group_validation.csv) · [by_cell.csv](by_cell.csv) · [by_seed.csv](by_seed.csv) · [plans.json](plans.json)

## Reproduction

[peng_cnn_blend.py](../../benchmarks/peng_cnn_blend.py) · [Setup and commands](../../benchmarks/README.md)

Run from the repository root after preparing the input files.

```bash
python -m benchmarks.peng_cnn_blend --artifacts artifacts --train-cnn
python -m benchmarks.peng_cnn_blend --artifacts artifacts --forecasts artifacts/cnn_curves --output artifacts/cnn_blend --stage select
python -m benchmarks.peng_cnn_blend --artifacts artifacts --forecasts artifacts/cnn_curves --output artifacts/cnn_blend --stage score
```

## Sources

- [10.3390/en19204805](https://doi.org/10.3390/en19204805)
- [www.mdpi.com](https://www.mdpi.com/1996-1073/19/20/4805#energies-19-04805-t010)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_cnn_blend/README.md)
