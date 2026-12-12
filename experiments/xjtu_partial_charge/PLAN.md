# XJTU | Partial-charge evaluation plan

Use Peng's six-regime split of 42 development cells and 13 test cells. Predict Wang SoH as 100 times the released capacity divided by 2 Ah. Reserve capacity for labels and a separate reference audit. Match raw charge records by their observable charge signatures.

Compare prefixes ending at 0.10, 0.25 and 0.50 Ah against the completed first stage. Restrict each prefix to samples available at its cutoff. Hold the underlying test records fixed for the duration comparison and report coverage separately. Select no threshold or hyperparameter using test error.

The [completed experiment](README.md) retains 5,585 common test observations. The matched subset isolates the effect of longer observation. It excludes charges too short for every cutoff and therefore cannot estimate availability in a sharing fleet.

## Reproduction

Follow the [experiment commands](README.md) from the repository root.

## Files and provenance

- [`results/target_audit.csv`](results/target_audit.csv)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_partial_charge/PLAN.md)
