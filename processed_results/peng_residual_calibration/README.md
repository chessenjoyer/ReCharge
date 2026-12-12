# Transferring a residual calibration curve across cells

For each group we estimated the median residual in local windows around a 2.5-point grid. Each estimate required at least five observations per cell and three cells. Corrections were clipped to one percentage point, shrunk by the number of supporting cells and interpolated.

The validation-selected blend retained 1.3783 / 0.8069 on pooled validation rows and 0.8367 / 0.7489 on the equal-group test. The calibration supplied no measurable improvement.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[comparison.csv](comparison.csv) · [paired_intervals.csv](paired_intervals.csv) · [test_cells.csv](test_cells.csv) · [plans.json](plans.json)

## Reproduction

[peng_residual_calibration.py](../../benchmarks/peng_residual_calibration.py) · [Setup and commands](../../benchmarks/README.md)

Run from the repository root after preparing the input files.

```bash
python -m benchmarks.peng_residual_calibration --artifacts artifacts --forecasts artifacts/peng_cnn_blend/curves
```

## Sources

- [www.mdpi.com](https://www.mdpi.com/1996-1073/19/20/4805#energies-19-04805-t010)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_residual_calibration/README.md)
