# Why did CNN validation gains disappear on 3C and satellite?

The original search assigned 30% to CBAM on 3C and 27% on satellite. Both validation errors fell on average, yet both test errors rose on all five cells. On 3C cell 4, for instance, the test score changed from 0.892 / 0.844 to 1.011 / 0.947.

The follow-up selected epochs in inner cell folds and compared blends using uncertainty across cells. The addition of a CNN can also change the other components. The score change therefore cannot be attributed to attention alone.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[published_blend_cells.csv](published_blend_cells.csv) · [nested_validation_groups.csv](nested_validation_groups.csv) · [nested_test_groups.csv](nested_test_groups.csv) · [weight_sensitivity.csv](weight_sensitivity.csv)

## Reproduction

[peng_cnn_stability.py](../../benchmarks/peng_cnn_stability.py) · [Setup and commands](../../benchmarks/README.md)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_cnn_stability/README.md)
