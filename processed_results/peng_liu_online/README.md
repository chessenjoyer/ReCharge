# Liu architectures on the online Peng split

Eight candidates cover two PIKAN sizes, PINN, two KAN sizes, MLP, CNN and Transformer. The Transformer treats the 17 features of one observation as tokens. This run used 16 epochs, three warm-up epochs and a maximum batch of 512.

On XJTU-2C standalone PIKAN_opt scored 1.9218 / 1.5258. The expanded blend changed 1.0290 / 0.8937 to 1.0209 / 0.8834. The online preprocessing and budget differ from Liu's Table 7.1. See the [longer run](../peng_liu_online_early_stopping/README.md).

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Liu candidates on the Peng split

| Group | Test rows | Local Peng replay | Original | Extended |
|---|---:|---:|---:|---:|
| XJTU-2C | 750 | 0.8345 / 0.6437 | 1.0290 / 0.8937 | 1.0209 / 0.8834 |
| XJTU-3C | 699 | 0.7793 / 0.6589 | 0.8527 / 0.6646 | 0.9963 / 0.8135 |
| XJTU-R2.5 | 1123 | 0.8470 / 0.6899 | 0.8052 / 0.6591 | 0.8052 / 0.6591 |
| XJTU-R3 | 1208 | 1.1586 / 1.0276 | 1.0667 / 0.9630 | 1.0062 / 0.9652 |
| XJTU-RW | 344 | 0.6016 / 0.5277 | 0.7325 / 0.6811 | 0.6421 / 0.5815 |
| XJTU-satellite | 1463 | 0.9255 / 0.7887 | 0.8310 / 0.6693 | 0.9175 / 0.7148 |
| TJU-1 | 4610 | 0.6465 / 0.6191 | 0.6781 / 0.6791 | 0.6781 / 0.6791 |
| TJU-2 | 5699 | 0.3601 / 0.3894 | 0.3286 / 0.3464 | 0.3526 / 0.3615 |
| TJU-3 | 1790 | 1.1101 / 1.2841 | 1.0991 / 1.2910 | 1.0991 / 1.2910 |
| HUST | 35592 | 2.0878 / 1.5381 | 1.6654 / 1.2741 | 1.6654 / 1.2741 |
| MIT | 14841 | 0.1776 / 0.1147 | 0.1855 / 0.1140 | 0.1855 / 0.1140 |

## Saved evidence

[comparison.csv](comparison.csv) · [models.csv](models.csv) · [by_seed.csv](by_seed.csv)

## Reproduction

[peng_liu_models.py](../../benchmarks/peng_liu_models.py) · [peng_liu_report.py](../../benchmarks/peng_liu_report.py) · [Setup and commands](../../benchmarks/README.md)

Run from the repository root after preparing the input files.

```bash
python -m benchmarks.peng_liu_models --artifacts artifacts --output artifacts/liu_peng_online_16epochs_replay --device cuda --epochs 16 --warmup-epochs 3 --patience 0
```

## Sources

- [USTC-AI4EEE/PIKAN · Model](https://github.com/USTC-AI4EEE/PIKAN/tree/c8087c41e2a31831f9f6518fb03858c38e711bee/Model)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_liu_online/README.md)
