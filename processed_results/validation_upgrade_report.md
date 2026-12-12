# Cell-level validation for PIKAN Opt

The experiment compared epochs 70, 95 and 120 and their mean prediction. It held out complete development cells for the main selection and used an alternative checkpoint chosen by MSE on rows from training cells. Published weights were excluded.

On XJTU B2 the prior model scored 0.803 / 0.675, grouped selection 0.738 / 0.599 and stability screening 0.780 / 0.650. The same test cells had appeared in earlier work.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[validation_protocols.csv](validation_protocols.csv) · [comparison.csv](comparison.csv) · [benchmark_table71.csv](benchmark_table71.csv)

## Reproduction

[replay.py](../benchmarks/replay.py) · [Setup and commands](../benchmarks/README.md)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/validation_upgrade_report.md)
