# Refitting the original neural implementations

The refits use seed 42, 16 charge descriptors and a cycle index. Networks train on neighboring observations and score the first row in each pair. The code uses the authors' architectures, optimizers and schedules, selects the checkpoint by validation MSE and scores the held-out cells.

The published loaders can split adjacent pairs at random within development cells. Validation pairs may therefore share observations. The XJTU comparison covers 5,355 common rows on 13 cells. An original checkpoint and an independently initialized refit answer different questions.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## PGKAN refit and online comparison

| Group | Cells | Matched rows | PGKAN refit | Online model |
|---|---:|---:|---:|---:|
| XJTU | 13 | 5355 | 1.0467 / 0.8648 | 1.0393 / 0.9132 |
| TJU | 26 | 11758 | 1.4191 / 1.2774 | 0.8624 / 0.8980 |
| MIT | 23 | 14170 | 0.7229 / 0.6325 | 0.2469 / 0.1987 |
| HUST | 20 | 35302 | 0.7162 / 0.5890 | 1.6955 / 1.3149 |

## Saved evidence

[metrics.csv](metrics.csv) · [paired.csv](paired.csv) · [pgkan_online.csv](pgkan_online.csv) · [wang_archive.csv](wang_archive.csv)

## Reproduction

[train_author_soh.py](../../benchmarks/train_author_soh.py) · [report_author_refits.py](../../benchmarks/report_author_refits.py) · [Setup and commands](../../benchmarks/README.md)

```bash
python -m benchmarks.train_author_soh --help
```

## Sources

- [10.1038/s41467-024-48779-z](https://doi.org/10.1038/s41467-024-48779-z)
- [10.1016/j.est.2026.120860](https://doi.org/10.1016/j.est.2026.120860)
- [10.1016/j.est.2026.124768](https://doi.org/10.1016/j.est.2026.124768)
- [wang-fujin/PINN4SOH · Ours](https://github.com/wang-fujin/PINN4SOH/tree/cc3cc5053caf38f04e0665f7f88cb109144d035e/results/Ours)
- [USTC-AI4EEE/PIKAN](https://github.com/USTC-AI4EEE/PIKAN/tree/c8087c41e2a31831f9f6518fb03858c38e711bee)
- [wang-fujin/PINN4SOH](https://github.com/wang-fujin/PINN4SOH/tree/cc3cc5053caf38f04e0665f7f88cb109144d035e)
- [USTC-AI4EEE/PGKAN](https://github.com/USTC-AI4EEE/PGKAN/tree/ab77ef14edc4b0c4cafa65771b834950a4292fb4)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/author_refit/README.md)
