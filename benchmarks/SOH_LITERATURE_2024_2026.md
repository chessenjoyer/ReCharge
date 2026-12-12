# Battery SoH studies and evaluation protocols, 2024–2026

This bibliography covers the studies reviewed for ReCharge through 2 December 2026. A meaningful numerical comparison requires the same target, held-out cells, observation cutoff, test rows and error formula. Peng's Table 10 was the primary published reference for the 16-feature online experiments. The raw-current XJTU study uses more information.

The dates follow the original review. They refer to first publication where available, with preprints and issue dates marked separately. The links identify the source of each method. The summaries describe its relevance to this project.

| Date | Paper | Evaluation detail |
|---|---|---|
| Oct 2026 | [Bo Peng et al.](https://doi.org/10.3390/en19204805) | Eight feature and model combinations in the 11-group online comparison |
| Oct 2026 | [Pengxiang Wang et al., SC-PINN](https://doi.org/10.3390/batteries12100414) | Ten-cycle GRU with a direction penalty and early-capacity normalization |
| Oct 2026 | [Yohannes et al., IAW-PI-EKAN](https://doi.org/10.1016/j.egyai.2026.100928) | Partial-charge estimation across chemistries |
| Sep 2026 | [Kuntambila and Chen](https://doi.org/10.1109/LSMC.2026.3739153) | Gaussian processes for simulated impedance and stress data |
| Sep 2026 | [Zhao et al., PGKAN](https://doi.org/10.1016/j.est.2026.124768) | Polynomial KAN constraints and pooled cell batches |
| Aug 2026 | [Yanyu Huang et al., PI-CTG](https://doi.org/10.1038/s41598-026-65728-6) | Transformer–GRU and degradation dynamics on CALCE |
| Jun 2026 | [Xiao et al., DT-PINN](https://doi.org/10.1016/j.est.2026.123208) | Twenty partial-charge features and discrete dynamics |
| Mar 2026 | [Tianwen Zhu et al., multitask PINN](https://doi.org/10.1609/aaai.v40i2.37143) | Joint learning across six XJTU modes |
| Mar 2026 | [Zhang et al., IHPINN](https://doi.org/10.1038/s41598-026-41913-5) | Physics-informed estimation on four collections |
| Feb 2026 | [Lei Liu et al., PIKAN](https://doi.org/10.1016/j.est.2026.120860) | The 11-group Table 7.1 reference |
| Feb 2026 (conference) | [Hossain et al., QPINN](https://doi.org/10.1109/TPEC67884.2026.11513144) | QPINN across eleven groups |
| Nov 2025 | [Huang et al., EFATransformer](https://doi.org/10.1109/TCE.2025.3631954) | Uses measured SoH history and nested cell validation |
| Oct 2025 | [Su et al.](https://doi.org/10.1016/j.xcrp.2025.102901) | Uses labeled observations in the new regime |
| Sep 2025 | [Luan et al., GAT–BiGRU–Res](https://doi.org/10.3390/s25195953) | Held-out cells A5–A8 on XJTU B1 |
| Sep 2025 | [Hu et al., PI-TFT-iDOA](https://doi.org/10.1016/j.energy.2025.138239) | Temporal prediction with discharge and energy features |
| Jun 2025 (preprint) | [Erickson et al., TabArena](https://doi.org/10.48550/arXiv.2506.16791) | General-purpose tabular benchmarking |
| May 2025 (preprint) | [Li, He and Liu, ACLA](https://doi.org/10.1016/j.jpowsour.2025.239046) | Voltage threshold times and early-life observations |
| Mar 2025 | [Yaming Liu et al., BatteryPINN](https://doi.org/10.1016/j.aei.2025.103211) | XJTU and TJU comparisons |
| May 2024 | [Fujin Wang et al., PINN4SOH](https://doi.org/10.1038/s41467-024-48779-z) | Source of the charge-feature tables and PINN baseline |
| Apr 2024 | [Pohlmann et al.](https://doi.org/10.1016/j.est.2024.111649) | Reduced charge descriptors and Gaussian process regression |
| Apr 2024 | [Liming Deng et al.](https://doi.org/10.3390/en17071679) | NASA lifetime prediction with rest and recovery effects |

## Additional controls from the literature

| Date | Paper | Evaluation detail |
|---|---|---|
| Dec 2026 issue | [Brahma and Relan](https://doi.org/10.1016/j.est.2026.124185) | Robust estimation |
| Aug 2026 issue | [Hahn](https://doi.org/10.1016/j.est.2026.122763) | Validity screening for probabilistic estimates |
| Jul 2026 issue | [Jiang et al.](https://doi.org/10.1016/j.est.2026.122293) | Ensemble weights that change with observations |
| May 2026 | [Abdelrahman and Liu](https://doi.org/10.1039/D6EB00042H) | Early-life trajectories and end-of-life prediction |

## Saved evidence

[liu_peng_common_rows.csv](../processed_results/architecture_search/liu_peng_common_rows.csv) · [peng_online_comparison.csv](../processed_results/architecture_search/peng_online_comparison.csv)

## Reproduction

[compare_articles.py](compare_articles.py) · [Setup and commands](README.md)

## Sources

- [wang-fujin/XJTU-Battery-Dataset-Papers-Summary](https://github.com/wang-fujin/XJTU-Battery-Dataset-Papers-Summary)
- [USTC-AI4EEE/PIKAN](https://github.com/USTC-AI4EEE/PIKAN#71-results-of-regular-experiments-on-four-datasets)
- [10.48550/arXiv.2604.10362](https://doi.org/10.48550/arXiv.2604.10362)
- [Huang2025a-2.png](https://raw.githubusercontent.com/wang-fujin/XJTU-Battery-Dataset-Papers-Summary/main/Figures/Huang2025a-2.png)
- [terencetaothucb/data-sufficiency-examination-of-transferable-lithium-ion-battery-state-of-health-estimation](https://github.com/terencetaothucb/data-sufficiency-examination-of-transferable-lithium-ion-battery-state-of-health-estimation)
- [10.52202/085713-0519](https://doi.org/10.52202/085713-0519)
- [10.48550/arXiv.2505.05803](https://doi.org/10.48550/arXiv.2505.05803)
- [Liu2025c-2.png](https://raw.githubusercontent.com/wang-fujin/XJTU-Battery-Dataset-Papers-Summary/main/Figures/Liu2025c-2.png)
- [wang-fujin/PINN4SOH](https://github.com/wang-fujin/PINN4SOH)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/benchmarks/SOH_LITERATURE_2024_2026.md)
