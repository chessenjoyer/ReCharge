# Estimating SoH from the first 0.1 Ah

The XJTU-2C experiment uses the initial 0.1 Ah of charging and compares attention with and without query/key rescaling. Of 3,120 source records, 2,219 from six cells supplied development data and 750 from cells 4 and 8 supplied test data.

Plain attention scored 0.8279 / 0.6583 on test. Rescaling helped validation but lost on these two cells. The retained rows match a later-stage feature protocol retrospectively. That eligibility rule still needs a prospective check at 0.1 Ah.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[validation.csv](validation.csv) · [test_by_cell.csv](test_by_cell.csv) · [test_by_seed.csv](test_by_seed.csv)

## Reproduction

[peng_initial_charge.py](../../benchmarks/peng_initial_charge.py) · [Setup and commands](../../benchmarks/README.md)

Run from the repository root after preparing the input files.

```bash
python -m benchmarks.peng_initial_charge --archive "Battery Dataset.zip" --artifacts artifacts --cache artifacts/initial_charge_xjtu2c.npz
```

## Sources

- [10.1016/j.est.2026.124250](https://doi.org/10.1016/j.est.2026.124250)
- [10.3390/en19204805](https://doi.org/10.3390/en19204805)
- [10.5281/zenodo.10963339](https://doi.org/10.5281/zenodo.10963339)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_initial_charge/README.md)
