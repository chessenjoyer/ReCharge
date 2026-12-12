# Shared training across the six XJTU batches

A common model uses training cells from all six batches. Each validation fold holds out complete cells across batches. Test cells remain outside training. The shared model has access to a larger training population than a separate model per batch.

The causal experiment outperformed both published minima in B2 and B5. The retrospective experiment also uses relative record length and full-record normalization. Read the [saved recipes](protocol/README.md) before comparing these results with the later charge-integral study.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[comparison.csv](comparison.csv) · [article_overview_by_batch.csv](article_overview_by_batch.csv) · [cv_phase_validation.csv](cv_phase_validation.csv)

## Reproduction

[replay.py](../../benchmarks/replay.py) · [Setup and commands](../../benchmarks/README.md)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/xjtu/xjtu_transfer_report.md)
