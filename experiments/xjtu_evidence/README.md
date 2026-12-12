# XJTU | How strong is the evidence for the expanded ensemble?

The [audited revision](https://github.com/chessenjoyer/ReCharge/tree/e2be4f60ca4aeded29f0f1b17595bdca6237c753) gives the expanded ReCharge ensemble the lowest six-regime mean RMSE and MAPE among 15 local implementations. The evidence supports this ranking on the stated split. It does not establish a world record.

## Recompute from saved predictions

The audit compares 15 estimators × 5 seeds × 13 test cells, giving 975 cell-level results. The recomputed scores agree within 1e-10. This verifies scoring of the stored predictions. It cannot verify every training decision or make a previously inspected holdout independent.

## All models by regime

Each entry is **RMSE in SoH percentage points / MAPE in percent**. For a given regime, average scores over cells and then take the median over seeds. The final column weights all six regimes equally. Training rows and input definitions appear in [the common protocol](../benchmark26/README.md).

| Method | 2C | 3C | R2.5 | R3 | RW | satellite | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original ReCharge | 0.0902 / 0.0707 | 0.0874 / 0.0597 | 0.1932 / 0.1141 | 0.1228 / 0.1045 | 0.2454 / 0.1814 | 0.2874 / 0.1909 | 0.1711 / 0.1202 |
| History CatBoost | 0.1020 / 0.0766 | 0.0928 / 0.0644 | 0.2019 / 0.1200 | 0.1272 / 0.1069 | 0.2459 / 0.1875 | 0.3115 / 0.1984 | 0.1802 / 0.1256 |
| BalanceNetwork at 240 | 0.1091 / 0.0875 | 0.0987 / 0.0716 | 0.2211 / 0.1342 | 0.2098 / 0.1764 | 0.3229 / 0.2464 | 0.3405 / 0.2066 | 0.2170 / 0.1538 |
| Profile CatBoost | 0.0883 / 0.0721 | 0.1101 / 0.0793 | 0.2047 / 0.1326 | 0.1993 / 0.1583 | 0.3074 / 0.2369 | 0.4468 / 0.3370 | 0.2261 / 0.1694 |
| CCT-Net | 0.2196 / 0.1195 | 0.1553 / 0.1224 | 0.2112 / 0.1274 | 0.1270 / 0.1027 | 0.2126 / 0.1685 | 0.1937 / 0.1376 | 0.1866 / 0.1297 |
| CNN–Transformer | 0.2141 / 0.1307 | 0.1588 / 0.1361 | 0.1902 / 0.1183 | 0.1515 / 0.1223 | 0.2251 / 0.1748 | 0.2109 / 0.1538 | 0.1918 / 0.1394 |
| SE-CNN-LSTM | 0.2085 / 0.1486 | 0.2042 / 0.1484 | 0.2453 / 0.1811 | 0.1409 / 0.1197 | 0.2404 / 0.1776 | 0.1807 / 0.1290 | 0.2033 / 0.1507 |
| SC-PINN | 0.1407 / 0.1025 | 0.1795 / 0.1332 | 0.2562 / 0.1879 | 0.2073 / 0.1606 | 0.2460 / 0.1800 | 0.1748 / 0.1405 | 0.2008 / 0.1508 |
| GRU | 0.1699 / 0.1210 | 0.1626 / 0.1254 | 0.2577 / 0.1881 | 0.2154 / 0.1645 | 0.2485 / 0.1882 | 0.1924 / 0.1368 | 0.2077 / 0.1540 |
| ReCharge on pairs | 0.0869 / 0.0697 | 0.0798 / 0.0559 | 0.1917 / 0.1108 | 0.1226 / 0.1011 | 0.2473 / 0.1860 | 0.3435 / 0.2049 | 0.1786 / 0.1214 |
| PGKAN | 0.1738 / 0.1490 | 0.2176 / 0.1908 | 0.2629 / 0.1958 | 0.1966 / 0.1497 | 0.4212 / 0.2934 | 0.3808 / 0.2496 | 0.2755 / 0.2047 |
| PIKAN_opt | 0.1632 / 0.1327 | 0.2221 / 0.1987 | 0.2491 / 0.1673 | 0.1720 / 0.1290 | 0.4074 / 0.2905 | 0.3304 / 0.2287 | 0.2574 / 0.1911 |
| IAW-PI-EKAN | 0.2439 / 0.1950 | 0.3505 / 0.2837 | 0.4247 / 0.3279 | 0.4864 / 0.4104 | 0.4640 / 0.3294 | 0.9635 / 0.4801 | 0.4888 / 0.3377 |
| PINN4SOH | 0.8989 / 0.6041 | 0.9222 / 0.8489 | 1.2144 / 0.9452 | 0.8648 / 0.6503 | 1.1150 / 0.8410 | 1.1983 / 0.8979 | 1.0356 / 0.7979 |
| Expanded ReCharge | 0.0982 / 0.0790 | 0.1027 / 0.0778 | 0.1840 / 0.1106 | 0.1084 / 0.0899 | 0.2143 / 0.1552 | 0.2274 / 0.1540 | 0.1558 / 0.1111 |

## Sensitivity to weighting and reference labels

| Aggregation | Expanded | Original | CCT-Net |
|---|---:|---:|---:|
| Six regimes | **0.1558 / 0.1111** | 0.1711 / 0.1202 | 0.1866 / 0.1297 |
| Equal weight per cell | **0.1512 / 0.1102** | 0.1643 / 0.1166 | 0.1832 / 0.1319 |
| Equal weight per row | **0.1719 / 0.1131** | 0.1999 / 0.1243 | 0.2014 / 0.1282 |
| Measured, 2C, 3C and R2.5 | 0.1283 / 0.0891 | **0.1236 / 0.0815** | 0.1954 / 0.1231 |
| Reconstructed, R3, RW and satellite | 0.1834 / **0.1330** | 0.2186 / 0.1590 | **0.1778** / 0.1362 |

The expanded model leads on the combined data under all three weighting rules. On the directly measured regimes the earlier ensemble is better. On reconstructed labels CCT-Net has the lowest RMSE among these three and the expanded ensemble has the lowest MAPE.

## Paired comparison with CCT-Net

The expanded model improves RMSE on 10 of 13 cells, MAPE on 10 and both on nine. Swapping the two models within whole cells yields 8,192 possible assignments. Holm adjustment covers ten tests.

| Paired comparison | RMSE | MAPE |
|---|---:|---:|
| Expanded minus CCT-Net | −0.03073 | −0.01862 |
| Assignments at least as extreme | 620 of 8 192 | 212 of 8 192 |
| Two-sided p, cells | 0.0757 | 0.0259 |
| Holm-adjusted p | 0.0757 | 0.0674 |
| Two-sided p, 64 regime assignments | 0.2500 | 0.1250 |

Neither adjusted p-value clears 0.05. Only six groups are available for the coarser regime-level check. These tests quantify variation across the observed cells with predictions held fixed.

## Scope of the literature comparison

[Peng et al., Table 10](https://www.mdpi.com/1996-1073/19/20/4805) use 16 descriptors. The [matching descriptor experiment](../online_challenge/README.md) gives mean RMSE 0.7430 against 0.8602 for the mean published minima. The 0.1558 result uses extra charge signals. Its difference from 0.8602 cannot be attributed to the architecture.

On [Peng's exact scoring indices](https://github.com/13927/srl-battery-soh/blob/27306249f439c68c06bdd0f6a8f9fb23cda8aa7b/results/battery/bexp64_scored_points.jsonl), 1,872 rows come from seven cells. The earlier model is more accurate on average. The ηq control uses early calibration, whereas ReCharge uses its development cells. The following comparison therefore aligns scoring positions without equalizing training information.

| Regime | Calibrated ηq | Original | Expanded | CCT-Net |
|---|---:|---:|---:|---:|
| 2C | 0.0884 / 0.0658 | 0.0951 / 0.0752 | 0.1003 / 0.0849 | 0.1262 / 0.1033 |
| 3C | 0.2516 / 0.2241 | 0.0756 / 0.0568 | 0.1068 / 0.0941 | 0.1811 / 0.1757 |
| R2.5 | 0.8078 / 0.7460 | 0.1140 / 0.0899 | 0.1129 / 0.0882 | 0.1360 / 0.1077 |

The candidate pool expanded after earlier results on the 13 test cells were available. Validation determined the numerical weights. An independent comparison would lock the candidate set, input definitions and primary metric before obtaining labels for new physical cells.

## Run from the repository root

Use a separate output directory to preserve the published CSV files.

```bash
python experiments/xjtu_evidence/audit_xjtu.py . --out runs/xjtu_audit
```

## Files and provenance

- [`audit_xjtu.py`](audit_xjtu.py)
- [`results/by_cell.csv`](results/by_cell.csv)
- [`results/by_mode.csv`](results/by_mode.csv)
- [`results/sensitivity.csv`](results/sensitivity.csv)
- [`results/paired_tests.csv`](results/paired_tests.csv)
- [`results/peng_3_8.csv`](results/peng_3_8.csv)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_evidence/README.md)
