# Eight chemistry-specific Yohannes benchmarks

Each chemistry has its own cell split. Before charge t the model receives seven descriptors from charge t−1, earlier history and the current index. After charge t the same-cycle descriptors become available. Stanford supplies a smoothed diagnostic target. Other datasets use the nominal capacities in the original protocol.

HNEI needed a separate alignment of the 30–70% window. On 1,202 matched test rows the local blend scored 0.4385 / 0.4678 against 0.5357 / 0.4504 for the authors' mean run. RMSE fell while MAPE rose. Across the eight matched retrospective comparisons, both errors were lower on five. These results do not describe the before-charge predictor.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Matched retrospective results

| Data | Rows | Local blend | Mean of ten run scores | Score of mean prediction |
|---|---:|---:|---:|---:|
| NCM | 2536 | 1.4880 / 1.2593 | 0.7148 / 0.5942 | 0.6784 / 0.5668 |
| NCA | 2123 | 0.2013 / 0.1926 | 0.3365 / 0.2798 | 0.3164 / 0.2604 |
| NCM_NCA | 1726 | 0.3706 / 0.3788 | 0.3868 / 0.3890 | 0.3693 / 0.3721 |
| LCO | 1153 | 0.4435 / 0.4012 | 0.5969 / 0.5317 | 0.5720 / 0.5128 |
| NCM_LCO | 1202 | 0.4385 / 0.4678 | 0.5357 / 0.4504 | 0.4733 / 0.4224 |
| LFP | 10430 | 0.7150 / 0.6230 | 0.7429 / 0.6707 | 0.6668 / 0.6125 |
| NA-ion | 942 | 0.2495 / 0.2394 | 0.1763 / 0.1614 | 0.1204 / 0.1100 |
| Stanford | 3894 | 0.4195 / 0.3689 | 0.7457 / 0.6486 | 0.6205 / 0.5171 |

## Saved evidence

[summary.csv](summary.csv) · [matched_offline.csv](matched_offline.csv) · [refit_blend.csv](refit_blend.csv) · [hnei_matched.csv](hnei_matched.csv) · [hnei_window_audit.csv](hnei_window_audit.csv)

## Reproduction

[all_chemistries.py](../../soh/yohannes/all_chemistries.py) · [yohannes_online_neural_blends.py](../../benchmarks/yohannes_online_neural_blends.py) · [Setup and commands](../../benchmarks/README.md)

Run from the repository root after preparing the input files.

```bash
python -m soh.yohannes.all_chemistries
python -m soh.yohannes.all_chemistries --after-charge-only
```

## Sources

- [zackjohan/IAW-PI-EKAN-for-SOH · ps-bo_and_feature_extraction](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH/tree/40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa/ps-bo_and_feature_extraction)
- [10.1016/j.egyai.2026.100928](https://doi.org/10.1016/j.egyai.2026.100928)
- [zackjohan/IAW-PI-EKAN-for-SOH](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH/tree/40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/yohannes_chemistries/README.md)
