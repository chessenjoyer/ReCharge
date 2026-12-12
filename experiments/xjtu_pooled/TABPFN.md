# XJTU | TabPFN v3 context and regime labels

TabPFN uses up to 2,048 labeled records per model. Compare separate models with a common context, with or without the operating regime visible. The same 13 test cells are held out in all three schemes.

| Training | Validation | Test |
|---|---:|---:|
| Separate | 1.5159 / 1.0632 | 1.0226 / 0.7828 |
| Pooled, hidden | 1.5451 / 1.1769 | 0.9920 / 0.8046 |
| Pooled, known | **1.4557 / 1.0172** | **0.9279 / 0.7049** |

| Regime | Separate | Pooled, hidden | Pooled, known | Peng RMSE |
|---|---:|---:|---:|---:|
| XJTU-2C | 0.9253 / 0.6531 | 0.8308 / 0.6577 | **0.7548 / 0.5252** | 0.830 |
| XJTU-3C | 0.7793 / 0.6589 | 1.1052 / 0.9655 | **0.7443 / 0.6048** | 0.780 |
| XJTU-R2.5 | 1.2525 / 0.9634 | **0.9128 / 0.7660** | 1.0505 / 0.8316 | 0.841 |
| XJTU-R3 | 1.5512 / 1.1256 | 1.4226 / 1.0448 | **1.4017 / 1.0061** | 1.177 |
| XJTU-RW | **0.6016 / 0.5277** | 0.8104 / 0.6905 | 0.7427 / 0.5511 | 0.607 |
| XJTU-satellite | 1.0257 / 0.7678 | **0.8702 / 0.7031** | 0.8736 / 0.7103 | 0.926 |

Pooling with regime labels lowers average RMSE from 1.0226 to 0.9279 and MAPE from 0.7828% to 0.7049%. RMSE improves in five regimes, with RW the exception. Removing the label still lowers average RMSE relative to separate models but increases MAPE. See [the split and context definitions](METHOD.md).

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```bash
python -m experiments.xjtu_pooled.tabpfn_probe --artifacts artifacts
```

## Files and provenance

- [`results/tabpfn_probe.csv`](results/tabpfn_probe.csv)
- [`results/tabpfn_by_seed.csv`](results/tabpfn_by_seed.csv)
- [`results/tabpfn_reference.csv`](results/tabpfn_reference.csv)
- [`results/tabpfn_validation_predictions.csv.gz`](results/tabpfn_validation_predictions.csv.gz)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_pooled/TABPFN.md)
