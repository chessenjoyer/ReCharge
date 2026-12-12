# Correcting an age trend on the Zhao PGKAN split

Ridge estimates the age trend on a quadratic spline with five knots in the square root of the absolute observation index. A boosting model learns residuals computed out of fold across cells. This age variable does not depend on total cell lifetime.

The mean changed from 0.9515 / 0.8193 to 0.9303 / 0.8036. XJTU and TJU improved on both metrics. MIT and HUST retained their earlier predictions.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Age correction by dataset

| Dataset | Test cells | Validation reference | Validation selected | Test reference | Test selected |
|---|---:|---:|---:|---:|---:|
| XJTU | 13 | 1.5995 / 1.2538 | 1.5612 / 1.2304 | 1.0524 / 0.9120 | 1.0035 / 0.8735 |
| TJU | 26 | 0.7917 / 0.7394 | 0.7725 / 0.7069 | 0.8624 / 0.8980 | 0.8265 / 0.8737 |
| MIT | 23 | 0.4127 / 0.2288 | 0.4127 / 0.2288 | 0.2573 / 0.2154 | 0.2573 / 0.2154 |
| HUST | 20 | 1.9625 / 1.4170 | 1.9625 / 1.4170 | 1.6340 / 1.2518 | 1.6340 / 1.2518 |

## Saved evidence

[comparison.csv](comparison.csv) · [paired_intervals.csv](paired_intervals.csv) · [test_cells.csv](test_cells.csv) · [validation.csv](validation.csv) · [plans.json](plans.json)

## Reproduction

[pgkan_age_residual.py](../../benchmarks/pgkan_age_residual.py) · [Setup and commands](../../benchmarks/README.md)

Run from the repository root after preparing the input files.

```bash
python -m benchmarks.pgkan_age_residual --artifacts artifacts --stage select
python -m benchmarks.pgkan_age_residual --artifacts artifacts --stage score
```

## Sources

- [10.1016/j.est.2026.124768](https://doi.org/10.1016/j.est.2026.124768)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/pgkan_age_residual/README.md)
