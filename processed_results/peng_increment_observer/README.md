# Ridge estimates of cycle-to-cycle changes

The candidate uses estimated changes in SoH. Adoption required lower pooled validation errors and a negative paired risk after adding one standard error across cells.

On XJTU-2C the pooled errors fell from 0.38795 / 0.30601 to 0.38260 / 0.30410. The adjusted risk remained positive at 0.00090 across six validation cells. The original prediction was retained.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[comparison.csv](comparison.csv) · [validation.csv](validation.csv) · [paired_intervals.csv](paired_intervals.csv) · [test_cells.csv](test_cells.csv) · [plans.json](plans.json)

## Reproduction

[peng_increment_observer.py](../../benchmarks/peng_increment_observer.py) · [Setup and commands](../../benchmarks/README.md)

Run from the repository root after preparing the input files.

```bash
python -m benchmarks.peng_increment_observer --artifacts artifacts --stage select
python -m benchmarks.peng_increment_observer --artifacts artifacts --stage score
```

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_increment_observer/README.md)
