# Network width on XJTU-2C

Three validation folds covered six cells and 2,219 observations. Two further cells supplied 750 test observations. New configurations used AdamW for 35 epochs under the same training contexts.

Increasing KAN width from 24 to 48 reduced validation RMSE from 0.925 to 0.847 but increased test RMSE from 1.318 to 1.325. The two test cells do not establish an optimal width.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[validation.csv](validation.csv) · [test.csv](test.csv) · [test_by_battery.csv](test_by_battery.csv) · [test_by_seed.csv](test_by_seed.csv)

## Reproduction

[peng_sequence_capacity.py](../../benchmarks/peng_sequence_capacity.py) · [Setup and commands](../../benchmarks/README.md)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_sequence_capacity/README.md)
