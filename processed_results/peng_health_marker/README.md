# A single monotone charge indicator

We tested a charge indicator on four groups and replayed the incumbent in seven. The curves used labeled training observations within each fold. Validation examined indicator weights of 2.5%, 10%, 25%, 50% and 100%. None passed selection. The result concerns this set of indicators and weights.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[comparison.csv](comparison.csv) · [validation_summary.csv](validation_summary.csv) · [validation_fits.csv](validation_fits.csv) · [validation.csv](validation.csv) · [plans.json](plans.json)

## Reproduction

[peng_health_marker.py](../../benchmarks/peng_health_marker.py) · [Setup and commands](../../benchmarks/README.md)

Run from the repository root after preparing the input files.

```bash
python -m benchmarks.peng_health_marker --artifacts artifacts --stage select
python -m benchmarks.peng_health_marker --artifacts artifacts --stage score
```

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_health_marker/README.md)
