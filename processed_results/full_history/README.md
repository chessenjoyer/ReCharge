# Retrospective estimates from complete cell records

The full recording supplies feature ranges for each cell. At an earlier cycle this includes later measurements, so these results describe retrospective analysis.

The first table in the original review reports lower RMSE and MAPE than the published minima for six of eleven groups. Subsequent comparisons reuse these cells. The compact blend table is a different selection stage. Relative error reduction equals 100 times one minus the new error divided by the reference error.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[selected_results.csv](selected_results.csv) · [per_battery_metrics.csv](per_battery_metrics.csv) · [comparison.csv](compact_five/comparison.csv)

## Reproduction

[replay.py](../../benchmarks/replay.py) · [refit.py](../../benchmarks/refit.py) · [Setup and commands](../../benchmarks/README.md)

## Sources

- [USTC-AI4EEE/PIKAN · dataloader.py#L44-L65](https://github.com/USTC-AI4EEE/PIKAN/blob/c8087c41e2a31831f9f6518fb03858c38e711bee/dataloader/dataloader.py#L44-L65)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/full_history/README.md)
