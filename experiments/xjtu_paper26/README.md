# XJTU | Convolutional sequence baselines

Compare [Liang's CCT-Net](https://doi.org/10.1016/j.est.2026.124183) with the same CNN–Transformer without CBAM, and [Zhang's SE-CNN-LSTM](https://doi.org/10.3390/wevj17100509). Each sequence uses ten charges and the 92 common features. Checkpoints are chosen on validation cells. The input definitions differ from the original papers.

| Model | Network parameters | Epoch | Validation | Test |
|---|---:|---:|---:|---:|
| ReCharge, two CatBoost models and BalanceNetwork | 8 131 in BalanceNetwork | 240 | 0.2845 / 0.1828 | **0.1711 / 0.1202** |
| Liang, CCT-Net | 18 328 | 190 | 0.3577 / 0.2491 | 0.1866 / 0.1297 |
| CNN–Transformer without CBAM | 17 761 | 200 | 0.3719 / 0.2590 | 0.1918 / 0.1394 |
| Zhang, SE-CNN-LSTM | 249 729 | 130 | 0.3636 / 0.2529 | 0.2033 / 0.1507 |

Adding attention reduces test RMSE from 0.1918 to 0.1866 under this setup. The original tree and network ensemble scores 0.1711. The [expanded ensemble](../benchmark26/README.md) separately tests the value of these networks as components. An individual model's score alone cannot establish its contribution to a blend.

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```bash
python -m experiments.xjtu_paper26.score --check
python -m pytest -q experiments/xjtu_paper26
```

```bash
python -m experiments.xjtu_frontier.run_charge extract --archive "Battery Dataset.zip"
python -m experiments.xjtu_paper26.run --data Data/cache/frontier --out runs/paper26
python -m experiments.xjtu_paper26.score --root runs/paper26
```

## Files and provenance

- [`../xjtu_frontier/README.md`](../xjtu_frontier/README.md)
- [`results/comparison.csv`](results/comparison.csv)
- [`results/by_group.csv`](results/by_group.csv)
- [`results/paired.csv`](results/paired.csv)
- [`results/validation.png`](results/validation.png)
- [`../../soh/peng/charge_attention.py`](../../soh/peng/charge_attention.py)
- [`models.py`](models.py)
- [`run.py`](run.py)
- [`../online_challenge/README.md`](../online_challenge/README.md)
- [`results/liang/plan.json`](results/liang/plan.json)
- [`results/plain/plan.json`](results/plain/plan.json)
- [`results/zhang/plan.json`](results/zhang/plan.json)
- [`../xjtu_frontier/charge_results/plan.json`](../xjtu_frontier/charge_results/plan.json)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_paper26/README.md)
