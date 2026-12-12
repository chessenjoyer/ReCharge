# XJTU | Validation results for model capacity

Each row compares the original pooled mixture with the selected larger configuration on the same development cells. Positive changes denote reductions in error. The last column counts cells with simultaneous reductions in both errors.

| Regime | Original | Selected | RMSE reduction | MAPE reduction | Both lower |
|---|---:|---:|---:|---:|---:|
| XJTU-2C | 0.8478 / 0.6636 | 0.8555 / 0.6573 | −0.90% | +0.95% | 3 of 6 |
| XJTU-3C | 1.5289 / 1.1396 | 1.4623 / 1.1163 | +4.36% | +2.04% | 6 of 12 |
| XJTU-R2.5 | 1.7270 / 1.2086 | 1.7776 / 1.2292 | −2.93% | −1.70% | 2 of 6 |
| XJTU-R3 | 0.8606 / 0.6679 | 0.8589 / 0.6561 | +0.20% | +1.76% | 4 of 6 |
| XJTU-RW | 1.4005 / 1.0458 | 1.2742 / 0.9674 | +9.02% | +7.50% | 5 of 6 |
| XJTU-satellite | 1.7297 / 1.4567 | 1.7193 / 1.4373 | +0.60% | +1.33% | 3 of 6 |

## Varying one component at a time

| Component | Weight | Change | Validation RMSE / MAPE | RMSE reduction | MAPE reduction |
|---|---:|---|---:|---:|---:|
| TabPFN | 48% | 2048 cycles, four estimates of TabPFN | 1.3800 / 1.0450 | −2.29% | −1.42% |
| TabPFN | 48% | 4096 cycles, two estimates of TabPFN | 1.3917 / 1.0414 | −3.16% | −1.07% |
| TabPFN | 48% | Entire fold, two estimates of TabPFN | 1.4331 / 1.0535 | −6.23% | −2.24% |
| MLP | 18% | Width 128 | 1.4063 / 1.0744 | −4.24% | −4.27% |
| MLP | 18% | Width 64 | 1.3447 / 1.0273 | +0.33% | +0.29% |
| PINN4SOH | 14% | Resample 512 pairs per epoch | 1.3578 / 1.0514 | −0.65% | −2.04% |
| PINN4SOH | 14% | Wider SoH network (×1.5) | 1.3497 / 1.0456 | −0.04% | −1.48% |
| Filter base CatBoost | 13% | Depth 7 | 1.3488 / 1.0282 | +0.02% | +0.21% |
| Filter base CatBoost | 13% | Depth 9 | 1.3431 / 1.0241 | +0.44% | +0.61% |
| RBF | 7% | 960 centers | 1.3347 / 1.0183 | +1.07% | +1.17% |
| RBF | 7% | All training rows | 1.3408 / 1.0138 | +0.61% | +1.60% |
| RBF | 7% | 480 centers | 1.3427 / 1.0229 | +0.48% | +0.72% |

The largest single improvement in RMSE comes from 960 RBF centers. A wider MLP and a longer TabPFN context can hurt. The joint configuration is chosen by validation before the [held-out comparison](README.md).

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Reproduction

Follow the [experiment commands](README.md) from the repository root.

## Files and provenance

- [`results/component_changes.png`](results/component_changes.png)
- [`results/single_model_changes.png`](results/single_model_changes.png)
- [`results/by_group.csv`](results/by_group.csv)
- [`results/comparison.csv`](results/comparison.csv)
- [`results/selection.json`](results/selection.json)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_capacity/TABLES.md)
