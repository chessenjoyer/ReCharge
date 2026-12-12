# Battery data and test splits

The [data loader](../dataloader/README.md) fetches processed data for [Liu's Table 7.1](https://github.com/USTC-AI4EEE/PIKAN#4-datasets). The other studies use their own [evaluation protocols](../Notebooks/README.md#protocols). All counts below refer to **Peng's split**. See [Peng, Appendix A](https://doi.org/10.3390/en19204805) and the [82 held-out cell IDs](../processed_results/full_suite/peng_battery_effect.csv).

## Cycle records

A row in the standard feature tables represents one cycle. The 16 inputs summarize charging. Some models add cycle number and features computed from earlier cycles. The target is the source capacity divided by nominal capacity. On XJTU R3, RW and satellite, this value can differ from the charge delivered during the same discharge. See the [target audit](../experiments/xjtu_partial_charge/results/target_audit.csv).

## XJTU

The 55 Lishen 18650 NCM cells have a nominal capacity of 2 Ah. A 1C current is 2 A. The six programs ran at room temperature. Cell IDs are local to a batch, so 2C cell 4 and RW cell 4 are distinct. [Experiment descriptions](https://wang-fujin.github.io/) · [Raw XJTU files](https://doi.org/10.5281/zenodo.10963339)

| Group | Batch | Cycling program | Total / test | Test IDs |
|---|---|---|---:|---|
| XJTU-2C | B1 | Charge at 2C, discharge at 1C to 2.5 V | 8 / 2 | 4, 8 |
| XJTU-3C | B2 | Charge at 3C, discharge at 1C to 2.5 V | 15 / 3 | 4, 8, 14 |
| XJTU-R2.5 | B3 | Charge at 2C, vary discharge from 0.5C to 5C between cycles to 2.5 V | 8 / 2 | 4, 8 |
| XJTU-R3 | B4 | Same variable discharge to 3.0 V, separate capacity measurement to 2.5 V | 8 / 2 | 4, 8 |
| XJTU-RW | B5 | Random-walk discharge at 2–8 A for 2–6 minutes per step to 3.0 V | 8 / 2 | 4, 8 |
| XJTU-satellite | B6 | Simulated satellite operation with 2C charge and 0.667C discharge during eclipses | 8 / 2 | 4, 8 |

Raw-curve experiments require `Battery Dataset.zip` from Zenodo. The verified archive has MD5 `a635cef9678e0de21f9d5c1f78a4342c`. See [partial-charge extraction](../experiments/xjtu_partial_charge/README.md) and the [raw-curve benchmark](../experiments/benchmark26/README.md).

## Other datasets

| Group | Cell | Cycling program | Total / test |
|---|---|---|---:|
| TJU-1 | NCA 18650, 3.5 Ah | Varied charge and temperature, 1C discharge | 66 / 13 |
| TJU-2 | NCM 18650, 3.5 Ah | Varied charge and temperature, 1C discharge | 55 / 11 |
| TJU-3 | Mixed NCM/NCA 18650, 2.5 Ah | 25 °C, 1–4C discharge | 9 / 2 |
| HUST | A123 APR18650M1A, LFP, 1.1 Ah | Common charge, 77 multistep discharge programs at 30 °C | 77 / 20 |
| MIT | A123 APR18650M1A, LFP, 1.1 Ah | Fast charge to 80% SoC, top-up and 4C discharge at 30 °C | 125 / 23 |

MIT pools batches dated 2017-05-12, 2017-06-30 and 2018-04-12.

[Yohannes](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH) uses a separate test split. Its dataset keys are `NCM` (XJTU), `NCA` and `NCM_NCA` (TJU), `LCO` (CALCE), `NCM_LCO` (HNEI), `LFP` (SNL), `Stanford` (NCA) and `NA-ion` (sodium-ion).

[Original Russian guide](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/Data/README.md)
