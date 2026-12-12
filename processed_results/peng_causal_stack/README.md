# Causal smoothing of charge-based estimates

The study covers 82 cells and 68,119 test cycles. The filter uses the current and earlier predictions. It reduced the group mean from 0.8431 / 0.7487 to 0.8349 / 0.7430. Validation activated the filter for XJTU-R3, XJTU-satellite, TJU-2 and HUST. It left seven groups unchanged. Evaluate the joint weight-and-filter search separately.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Test scores by group

| Group | Local Peng replay | Original | Filter |
|---|---:|---:|---:|
| XJTU-2C | 0.8345 / 0.6437 | 1.0290 / 0.8937 | 1.0290 / 0.8937 |
| XJTU-3C | 0.7793 / 0.6589 | 0.8527 / 0.6646 | 0.8527 / 0.6646 |
| XJTU-R2.5 | 0.8470 / 0.6899 | 0.8052 / 0.6591 | 0.8052 / 0.6591 |
| XJTU-R3 | 1.1586 / 1.0276 | 1.0667 / 0.9630 | 1.0410 / 0.9489 |
| XJTU-RW | 0.6016 / 0.5277 | 0.7325 / 0.6811 | 0.7325 / 0.6811 |
| XJTU-satellite | 0.9255 / 0.7887 | 0.8310 / 0.6693 | 0.7898 / 0.6346 |
| TJU-1 | 0.6465 / 0.6191 | 0.6781 / 0.6791 | 0.6781 / 0.6791 |
| TJU-2 | 0.3601 / 0.3894 | 0.3286 / 0.3464 | 0.3270 / 0.3451 |
| TJU-3 | 1.1101 / 1.2841 | 1.0991 / 1.2910 | 1.0991 / 1.2910 |
| HUST | 2.0878 / 1.5381 | 1.6654 / 1.2741 | 1.6445 / 1.2622 |
| MIT | 0.1776 / 0.1147 | 0.1855 / 0.1140 | 0.1855 / 0.1140 |

## Saved evidence

[comparison.csv](comparison.csv) · [by_group.csv](by_group.csv) · [by_seed.csv](by_seed.csv)

## Reproduction

[peng_causal_stack.py](../../benchmarks/peng_causal_stack.py) · [Setup and commands](../../benchmarks/README.md)

## Sources

- [10.3390/en19204805](https://doi.org/10.3390/en19204805)
- [www.sciencedirect.com](https://www.sciencedirect.com/science/article/pii/S0148296316303952)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_causal_stack/README.md)
