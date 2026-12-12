# IAW-PI-EKAN and E-KAN on XJTU/NCM

Yohannes and colleagues select a partial charging window with PS-BO. For XJTU/NCM the range is 53–97% SoC. The physics model uses trainable weights for the data, dynamics and direction losses. E-KAN retains only the data term.

One three-component control combined Transformer seeds 44 and 52 with a three-neighbor profile estimator and scored 0.5508 / 0.4695. Some other controls smooth the complete record and require future observations. Compare only models with the same window and target timing. The archive includes recurrent predictions on 2,392 rows and cannot be treated as identical to the 2,536-row NCM comparison.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[article_runs.csv](article_runs.csv) · [metrics_ensembles.csv](metrics_ensembles.csv) · [metrics_per_regime.csv](metrics_per_regime.csv) · [ncm_compact_comparison.csv](ncm_compact_comparison.csv)

## Reproduction

[xjtu_ncm_compact.py](../../soh/yohannes/xjtu_ncm_compact.py) · [refit.py](../../benchmarks/refit.py) · [Setup and commands](../../benchmarks/README.md)

## Sources

- [10.1016/j.egyai.2026.100928](https://doi.org/10.1016/j.egyai.2026.100928)
- [zackjohan/IAW-PI-EKAN-for-SOH](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH/tree/40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa)
- [zackjohan/IAW-PI-EKAN-for-SOH · SOH_estimation](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH/tree/40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa/Results/SOH_estimation)
- [zackjohan/IAW-PI-EKAN-for-SOH · dataloader.py](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH/blob/40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa/dataloader/dataloader.py)
- [zackjohan/IAW-PI-EKAN-for-SOH · xjtu_ncm_psbo.py](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH/blob/40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa/ps-bo_and_feature_extraction/xjtu_ncm_psbo.py)
- [zackjohan/IAW-PI-EKAN-for-SOH · SOC_Metrics_Summary_All_Datasets.csv](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH/blob/40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa/Figures/figure_6/SOC_Metrics_Summary_All_Datasets.csv)
- [zackjohan/IAW-PI-EKAN-for-SOH · summaries.csv](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH/blob/40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa/Figures/figure_12/summaries.csv)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/pi_ekan/README.md)
