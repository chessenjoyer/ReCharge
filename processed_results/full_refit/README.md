# Refitting fixed Liu and Yohannes configurations

The CUDA replay used PyTorch 2.11.0+cu128. It covered 11 Liu configurations on 66,751 matched rows and the Yohannes NCM split on 2,536 rows.

Two XJTU B1 runs produced 0.331205 / 0.294962. The NCM replay produced 0.494221 / 0.416006. These values check a saved recipe under its own protocol. They do not measure performance on new cells.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

The matched lists contain 66,751 Liu rows, of which 66,680 enter the recorded metric. Use the scored count when reconstructing the error.

## Liu refit on matched rows

| Group | Matched | Scored | ReCharge | Article minima |
|---|---:|---:|---:|---:|
| XJTU_B1 | 732 | 731 | 0.3312 / 0.2950 | 0.3900 / 0.3100 |
| XJTU_B2 | 669 | 667 | 0.6321 / 0.5487 | 0.9300 / 0.8500 |
| XJTU_B3 | 1092 | 1091 | 0.7284 / 0.6012 | 0.8000 / 0.6600 |
| XJTU_B4 | 1190 | 1189 | 0.4027 / 0.3945 | 0.5900 / 0.5000 |
| XJTU_B5 | 322 | 321 | 0.3215 / 0.2655 | 0.9300 / 0.7700 |
| XJTU_B6 | 1350 | 1349 | 0.5059 / 0.3343 | 0.6600 / 0.4300 |
| TJU_B1 | 4527 | 4515 | 0.5614 / 0.5886 | 0.9700 / 0.8800 |
| TJU_B2 | 5640 | 5630 | 0.3233 / 0.3300 | 1.2000 / 1.1800 |
| TJU_B3 | 1757 | 1756 | 0.3401 / 0.4002 | 0.5100 / 0.5400 |
| MIT | 14170 | 14148 | 0.1515 / 0.1230 | 0.6700 / 0.5900 |
| HUST | 35302 | 35283 | 0.4704 / 0.4209 | 0.6600 / 0.5700 |

## Saved evidence

[liu.csv](liu.csv) · [liu_members.csv](liu_members.csv) · [yohannes.csv](yohannes.csv) · [yohannes_members.csv](yohannes_members.csv) · [yohannes_training.csv](yohannes_training.csv)

## Reproduction

[refit.py](../../benchmarks/refit.py) · [Setup and commands](../../benchmarks/README.md)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/full_refit/README.md)
