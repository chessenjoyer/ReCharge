# Physics-informed networks on charge histories

How do three published learning objectives compare under the same XJTU input and scoring rules? Each adaptation uses 92 inputs at the end of charge. Training pairs are consecutive observations of one cell. The 42 development cells determine the checkpoint. Five refits predict the same 13 held-out cells.

| Model | Parameters | Epoch | Validation, 42 cells | Test, 13 cells |
|---|---:|---:|---:|---:|
| [PIKAN_opt · Liu](results/liu/summary.csv) | 267 960 | 190 | **0.4183 / 0.3141** | **0.2574 / 0.1911** |
| [IAW-PI-EKAN · Yohannes](results/yohannes/summary.csv) | 38 203 | 180 | 0.7799 / 0.4827 | 0.4888 / 0.3377 |
| [PINN4SOH · Wang](results/wang/summary.csv) | 27 162 | 170 | 1.0976 / 0.8643 | 1.0356 / 0.7979 |

Liu's PIKAN_opt gives the lowest RMSE of these three networks in all six regimes. Architecture, optimization and loss change together. For an isolated comparison of loss terms, see the [Wang ablation](../xjtu_wang_loss_ablation/README.md).

[Wang](https://doi.org/10.1038/s41467-024-48779-z) uses a learned dynamics function. [Liu](https://doi.org/10.1016/j.est.2026.120860) adds a KAN estimator. [Yohannes](https://doi.org/10.1016/j.egyai.2026.100928) uses adaptive loss weights and a sinusoidal KAN. We adapted input dimensions and used a common maximum of 200 epochs, including for the model originally trained for up to 500 epochs.

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

### Check the stored scores

```bash
python -m experiments.charge_pinn.score --check experiments/charge_pinn/results/wang experiments/charge_pinn/results/liu experiments/charge_pinn/results/yohannes
```

### Refit after supplying the archive and upstream code

```bash
python -m experiments.xjtu_frontier.run_charge extract --archive "Battery Dataset.zip" --data ../output/online_frontier/check_data
python -m experiments.charge_pinn.run wang
python -m experiments.charge_pinn.run liu
python -m experiments.charge_pinn.yohannes
python -m experiments.charge_pinn.score ../output/charge_pinn/wang ../output/charge_pinn/liu ../output/charge_pinn/yohannes
```

### Test the implementation

```bash
python -m pytest -q experiments/charge_pinn
python -m experiments.charge_pinn.check_loss wang
python -m experiments.charge_pinn.check_loss liu
```

## Files and provenance

- [`../xjtu_frontier/charge_results/summary.csv`](../xjtu_frontier/charge_results/summary.csv)
- [`../../soh/online/charge.py`](../../soh/online/charge.py)
- [`../../soh/online/features.py`](../../soh/online/features.py)
- [`../xjtu_frontier/run_charge.py`](../xjtu_frontier/run_charge.py)
- [`authors.py`](authors.py)
- [`yohannes.py`](yohannes.py)
- [`score.py`](score.py)
- [`check_loss.py`](check_loss.py)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/charge_pinn/README.md)
