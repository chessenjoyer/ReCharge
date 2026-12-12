# How preprocessing changes SoH benchmark results

The matched experiment used 82 cells and 68,158 test rows in 11 groups. Ridge, HistGB and eight neural candidates shared the same split. We used three cell-level validation folds and refitted the selected components. The neural screen used 18 epochs with seed 42.

With HistGB held fixed, full-record preprocessing lowered both errors in five groups. Changing age alone improved seven groups and changing signal scaling alone improved four. Neither intervention is available when the record is still growing.

The separate Liu–Peng comparison matches cell ID, source row and target. It covers 5,355 common XJTU observations on 13 cells. A shared dataset name alone does not ensure identical targets or scoring rows.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Matched features and validation-selected models

| Data available at prediction time | Single model | Blend |
|---|---:|---:|
| Training-only scaling and absolute age | 1.0539 / 0.9459 | 0.9809 / 0.8896 |
| Complete-record scaling and absolute age | 0.9873 / 0.8744 | 0.9774 / 0.8800 |
| Complete-record scaling and relative age | 0.8860 / 0.8029 | 0.8880 / 0.8164 |

The last two rows are retrospective controls. See the [matched protocol](../processed_results/full_suite/matched_protocol.json) and the [weight table](../processed_results/full_suite/matched_weights.csv).

## Saved evidence

[mode_ablation.csv](../processed_results/architecture_search/mode_ablation.csv) · [mode_ablation_by_cell.csv](../processed_results/architecture_search/mode_ablation_by_cell.csv) · [liu_peng_common_rows.csv](../processed_results/architecture_search/liu_peng_common_rows.csv)

## Reproduction

[compare_modes.py](compare_modes.py) · [search.py](search.py) · [report_matched_modes.py](report_matched_modes.py) · [Setup and commands](README.md)

```bash
python -m benchmarks.compare_modes --output artifacts/mode_ablation
```

## Sources

- [10.1016/j.est.2026.120860](https://doi.org/10.1016/j.est.2026.120860)
- [10.3390/en19204805](https://doi.org/10.3390/en19204805)
- [10.1038/s41467-024-48779-z](https://doi.org/10.1038/s41467-024-48779-z)
- [USTC-AI4EEE/PGKAN](https://github.com/USTC-AI4EEE/PGKAN/tree/ab77ef14edc4b0c4cafa65771b834950a4292fb4)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/benchmarks/COMPARISONS.md)
