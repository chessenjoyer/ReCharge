# Capacity scaling on XJTU-2C

Each network receives ten consecutive observations with 16 charge features and one age coordinate per step. KAN flattens the window into 170 values. The five-network blend scored 1.001 / 0.805 against 1.029 / 0.894 for the reference. Both raw TabPFN and the history-based GBDT were better on these two cells. The size sweep alone does not establish a general optimum.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[curve.csv](curve.csv) · [test.csv](test.csv) · [test_by_battery.csv](test_by_battery.csv) · [test_by_seed.csv](test_by_seed.csv)

## Reproduction

[peng_capacity_plateau.py](../../benchmarks/peng_capacity_plateau.py) · [Setup and commands](../../benchmarks/README.md)

Run from the repository root after preparing the input files.

```bash
python -m benchmarks.peng_capacity_plateau --sources artifacts/article_sources --reference artifacts/soh_peng_full_20261201/XJTU-2C --output artifacts/xjtu_2c_plateau_repeat --device cuda
```

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_capacity_plateau/README.md)
