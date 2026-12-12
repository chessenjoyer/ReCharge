# Correcting deviations from a local SoH trend

A correction moves the current estimate halfway or fully toward a local trend. The adaptive version reduces the adjustment when the ensemble members agree on the sign of the deviation. It uses no later observations.

On XJTU-R3 validation changed from 0.9008 / 0.8000 to 0.8994 / 0.7994. Test errors changed from 1.0410 / 0.9489 to 1.0408 / 0.9478. The effect is small compared with the between-cell variability.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Current and filtered estimates

| Group | Validation reference | Validation selected | Test reference | Test selected |
|---|---:|---:|---:|---:|
| XJTU-2C | 0.3879 / 0.3060 | 0.3879 / 0.3060 | 1.0201 / 0.8823 | 1.0201 / 0.8823 |
| XJTU-3C | 1.2326 / 0.9407 | 1.2326 / 0.9407 | 0.9856 / 0.8082 | 0.9856 / 0.8082 |
| XJTU-R2.5 | 0.9083 / 0.6619 | 0.9083 / 0.6619 | 0.6465 / 0.5077 | 0.6465 / 0.5077 |
| XJTU-R3 | 0.9008 / 0.8000 | 0.8994 / 0.7994 | 1.0410 / 0.9489 | 1.0408 / 0.9478 |
| XJTU-RW | 0.7151 / 0.5488 | 0.7151 / 0.5488 | 0.7165 / 0.6643 | 0.7165 / 0.6643 |
| XJTU-satellite | 1.2397 / 1.0572 | 1.2017 / 1.0263 | 0.8731 / 0.7380 | 0.8108 / 0.6841 |
| TJU-1 | 0.7053 / 0.6647 | 0.7053 / 0.6647 | 0.6781 / 0.6791 | 0.6781 / 0.6791 |
| TJU-2 | 0.4499 / 0.4095 | 0.4499 / 0.4095 | 0.3270 / 0.3451 | 0.3270 / 0.3451 |
| TJU-3 | 0.4703 / 0.4969 | 0.4703 / 0.4969 | 1.0982 / 1.2901 | 1.0982 / 1.2901 |
| HUST | 1.9744 / 1.3636 | 1.9727 / 1.3613 | 1.6433 / 1.2624 | 1.6405 / 1.2599 |
| MIT | 0.2450 / 0.1404 | 0.2430 / 0.1397 | 0.1744 / 0.1119 | 0.1710 / 0.1107 |

## Saved evidence

[comparison.csv](comparison.csv) · [paired_intervals.csv](paired_intervals.csv) · [test_cells.csv](test_cells.csv) · [validation.csv](validation.csv) · [plans.json](plans.json)

## Reproduction

[peng_innovation_filter.py](../../benchmarks/peng_innovation_filter.py) · [Setup and commands](../../benchmarks/README.md)

Run from the repository root after preparing the input files.

```bash
python -m benchmarks.peng_innovation_filter --artifacts artifacts --stage select
python -m benchmarks.peng_innovation_filter --artifacts artifacts --stage score
```

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_innovation_filter/README.md)
