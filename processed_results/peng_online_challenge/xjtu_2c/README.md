# Where the XJTU-2C gap arises

Six cells supplied development data and two supplied 750 test rows. The comparison uses the 81-feature history GBDT and a frozen ReCharge blend over seeds 0–4.

On cell 4, ReCharge scored 0.507 / 0.452 against 0.568 / 0.447 for GBDT. On cell 8, the scores were 1.663 / 1.503 and 1.106 / 0.839. The second cell explains the aggregate shortfall. Its labels cannot guide the correction fitted on development cells.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[phase_by_seed.csv](phase_by_seed.csv) · [validation_grid.csv](validation_grid.csv)

## Reproduction

[xjtu_2c_gap.py](../../../benchmarks/xjtu_2c_gap.py) · [Setup and commands](../../../benchmarks/README.md)

Run from the repository root after preparing the input files.

```bash
python -m benchmarks.xjtu_2c_gap --author artifacts/article_sources/peng_srl_soh --data artifacts/article_sources/wang_pinn4soh_full/data --base artifacts/full_run/peng --output artifacts/xjtu_2c_gap
```

## Sources

- [10.3390/en19204805](https://doi.org/10.3390/en19204805)
- [13927/srl-battery-soh · protocols.py](https://github.com/13927/srl-battery-soh/blob/27306249f439c68c06bdd0f6a8f9fb23cda8aa7b/battery_lab/protocols.py)
- [USTC-AI4EEE/PIKAN · main_our_models_optimize_XJTU.py#L104-L151](https://github.com/USTC-AI4EEE/PIKAN/blob/c8087c41e2a31831f9f6518fb03858c38e711bee/main_our_models_optimize_XJTU.py#L104-L151)
- [USTC-AI4EEE/PIKAN · PIKAN_opt.py#L224-L240](https://github.com/USTC-AI4EEE/PIKAN/blob/c8087c41e2a31831f9f6518fb03858c38e711bee/Model/PIKAN_opt.py#L224-L240)
- [wang-fujin/PINN4SOH · Model.py#L277-L314](https://github.com/wang-fujin/PINN4SOH/blob/cc3cc5053caf38f04e0665f7f88cb109144d035e/Model/Model.py#L277-L314)
- [USTC-AI4EEE/PGKAN · PGKAN.py#L657-L711](https://github.com/USTC-AI4EEE/PGKAN/blob/ab77ef14edc4b0c4cafa65771b834950a4292fb4/Model/PGKAN.py#L657-L711)
- [zackjohan/IAW-PI-EKAN-for-SOH · training.py#L2050-L2090](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH/blob/40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa/util/training.py#L2050-L2090)
- [zackjohan/IAW-PI-EKAN-for-SOH · training.py#L265-L290](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH/blob/40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa/util/training.py#L265-L290)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_online_challenge/xjtu_2c/README.md)
