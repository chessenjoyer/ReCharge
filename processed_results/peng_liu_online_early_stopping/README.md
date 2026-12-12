# Early stopping and longer training for Liu architectures

Each of eight networks trained for up to 200 epochs, including 30 warm-up epochs, with patience 20. Inner validation selected an epoch per fold and seed by mean cell RMSE. The network was refitted on its training context. Outer validation selected ensemble weights.

Mean standalone PIKAN_opt RMSE fell from 2.7976 to 1.0724. Mean blend RMSE changed from 0.8517 to 0.8563. The learning schedule and stopping criterion changed along with the budget.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

The change in training budget also changed warm-up and checkpoint selection. It cannot isolate the effect of epoch count.

## Sensitivity to the training budget

| Group | PIKAN 16 epochs | PIKAN up to 200 | Blend 16 epochs | Blend up to 200 |
|---|---:|---:|---:|---:|
| XJTU-2C | 1.9218 / 1.5258 | 1.1615 / 0.8203 | 1.0209 / 0.8834 | 1.0250 / 0.8857 |
| XJTU-3C | 3.2416 / 2.9489 | 0.8463 / 0.7405 | 0.9963 / 0.8135 | 0.8527 / 0.6646 |
| XJTU-R2.5 | 1.8097 / 1.3548 | 1.2368 / 0.9766 | 0.8052 / 0.6591 | 0.8101 / 0.6717 |
| XJTU-R3 | 3.8641 / 3.0839 | 1.5893 / 1.3988 | 1.0062 / 0.9652 | 1.2629 / 1.2066 |
| XJTU-RW | 3.9328 / 3.2371 | 0.6774 / 0.5923 | 0.6421 / 0.5815 | 0.5902 / 0.5180 |
| XJTU-satellite | 2.2647 / 1.4637 | 1.5188 / 1.0589 | 0.9175 / 0.7148 | 0.9291 / 0.7268 |
| TJU-1 | 3.9106 / 4.0296 | 0.9263 / 0.9048 | 0.6781 / 0.6791 | 0.6781 / 0.6791 |
| TJU-2 | 1.7805 / 1.7150 | 0.4343 / 0.4375 | 0.3526 / 0.3615 | 0.3422 / 0.3513 |
| TJU-3 | 1.4512 / 1.6062 | 1.1110 / 1.2828 | 1.0991 / 1.2910 | 1.0778 / 1.2719 |
| HUST | 3.4829 / 2.8372 | 1.8777 / 1.4176 | 1.6654 / 1.2741 | 1.6654 / 1.2741 |
| MIT | 3.1138 / 2.5111 | 0.4170 / 0.2982 | 0.1855 / 0.1140 | 0.1855 / 0.1140 |

## Saved evidence

[budget_comparison.csv](budget_comparison.csv) · [comparison.csv](comparison.csv) · [epochs.csv](epochs.csv) · [models.csv](models.csv)

## Reproduction

[peng_liu_models.py](../../benchmarks/peng_liu_models.py) · [peng_liu_report.py](../../benchmarks/peng_liu_report.py) · [Setup and commands](../../benchmarks/README.md)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_liu_online_early_stopping/README.md)
