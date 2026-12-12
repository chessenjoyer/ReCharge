# XJTU | A learned correction to a degradation curve

Estimate current capacity divided by 2 Ah using a 64–32 MLP. Expand 16 charge descriptors with the fraction of charge in the constant-voltage phase and estimated mean constant-current phase current. Three history representations of these 18 signals give 54 values. The cell's measured capacity is reserved for scoring.

| Regime | Output | Epoch | RMSE, pp | MAPE, % |
|---|---|---:|---:|---:|
| [Known](results/trials.csv) | Linear | 260 | 1.4615 | 1.0409 |
| Known | Degradation curve, L = 0.10 | 260 | 1.1461 | 0.8362 |
| [Hidden](blind/trials.csv) | Linear | 120 | 1.6299 | 1.2516 |
| Hidden | Degradation curve, L = 0.10 | 120 | 1.3907 | 1.0762 |

With a known regime, using the degradation curve and a correction bounded at 0.10 reduces validation RMSE from 1.4615 to 1.1461. With the label hidden it falls from 1.6299 to 1.3907. Compare outputs within each regime-availability setting because the selected training durations differ. See also [separate curves](../xjtu_separate_curve/README.md).

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```powershell
python -m experiments.xjtu_transfer_pinn.experiment --artifacts ../artifacts
python -m experiments.xjtu_transfer_pinn.experiment --artifacts ../artifacts --blind
python -m pytest -q experiments/xjtu_transfer_pinn
```

## Files and provenance

- [`../xjtu_pooled/protocol.py`](../xjtu_pooled/protocol.py)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_transfer_pinn/README.md)
