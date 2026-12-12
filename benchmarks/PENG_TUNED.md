# Peng protocol with 24 candidates per group

The input consists of the completed charge and earlier observations from that cell. We evaluated 24 configurations in three development folds for each of 11 groups and scored 68,119 observations on 82 held-out cells. We normalized each validation error by the corresponding Ridge error and averaged the two ratios.

The greedy blend improved on the best validation-selected single candidate but did not improve on the earlier trend ensemble. Peng reports a best RMSE by group in Table 10. The publication does not supply the corresponding MAPE for this comparison.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

| Method | Mean test RMSE | Mean test MAPE |
|---|---:|---:|
| Published group minima | 0.8669 | Unreported |
| Earlier trend blend | 0.8552 | 0.7607 |
| Single candidate selected by validation | 0.9765 | 0.8297 |
| Greedy blend | 0.8828 | 0.7838 |

[Which families entered the blend?](../processed_results/architecture_search/peng_tuned_diagnostics.md)

## Saved evidence

[peng_tuned_comparison.csv](../processed_results/architecture_search/peng_tuned_comparison.csv) · [peng_tuned_trials.csv](../processed_results/architecture_search/peng_tuned_trials.csv) · [peng_tuned_by_seed.csv](../processed_results/architecture_search/peng_tuned_by_seed.csv)

## Reproduction

[peng_tuned.py](peng_tuned.py) · [report_peng_tuned.py](report_peng_tuned.py) · [Setup and commands](README.md)

```bash
python -m benchmarks.peng_tuned --help
```

## Sources

- [10.1038/s41467-024-48779-z](https://doi.org/10.1038/s41467-024-48779-z)
- [USTC-AI4EEE/PIKAN](https://github.com/USTC-AI4EEE/PIKAN)
- [10.1016/j.est.2026.120860](https://doi.org/10.1016/j.est.2026.120860)
- [13927/srl-battery-soh](https://github.com/13927/srl-battery-soh)
- [wang-fujin/PINN4SOH · data](https://github.com/wang-fujin/PINN4SOH/tree/cc3cc5053caf38f04e0665f7f88cb109144d035e/data)
- [huggingface.co](https://huggingface.co/Prior-Labs/tabpfn_3)
- [10.3390/en19204805](https://doi.org/10.3390/en19204805)
- [13927/srl-battery-soh · bexp60_strict_tabpfn_cpu.py](https://github.com/13927/srl-battery-soh/blob/27306249f439c68c06bdd0f6a8f9fb23cda8aa7b/experiments/bexp60_strict_tabpfn_cpu.py)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/benchmarks/PENG_TUNED.md)
