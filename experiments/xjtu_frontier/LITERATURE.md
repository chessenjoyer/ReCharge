# XJTU | Reading published comparisons

[Peng, Wang and Zhang, Table 10](https://doi.org/10.3390/en19204805) report eight model and feature combinations. The first numeric column below is the same GBDT on the released descriptors in every regime. The second takes the lowest reported test RMSE within each regime. Both columns use percentage points of SoH.

| Regime | GBDT, raw inputs | Minimum of eight | Configuration at minimum |
|---|---:|---:|---|
| 2C | 0.918 | 0.830 | GBDT with history |
| 3C | 0.864 | 0.780 | TabPFN, raw features |
| R2.5 | 0.841 | 0.841 | GBDT, raw features |
| R3 | 1.343 | 1.177 | GBDT relative to first observation |
| RW | 0.664 | 0.607 | TabPFN, raw features |
| satellite | 1.224 | 0.926 | TabPFN with history |
| **Mean** | **0.9757** | **0.8602** | |

The mean of 0.8602 is a retrospective reference across columns. A deployment needs a rule chosen without seeing the test labels. For a common-input check see [the 16-feature replay](../online_comparisons/README.md). For new measurements compare [charge-curve methods](../benchmark26/README.md) with one another.

## Follow-up experiments

[Chen et al.](https://doi.org/10.1016/j.measurement.2025.118233) motivate controlled transfer using short charge segments. Match the number of labeled target cells for transfer and local training. The [CORA dataset](https://doi.org/10.34810/DATA2395) can probe missing measurements and imbalance in a multi-cell pack. Its single pack cannot establish cross-pack generalization. See also the [literature screening criteria](../xjtu_stream/BENCHMARKS.md).

## Reproduction

Follow the [experiment commands](README.md) from the repository root.

## Files and provenance

- [`../xjtu_pooled/results/plan.json`](../xjtu_pooled/results/plan.json)
- [`../xjtu_partial_charge/results/target_audit.csv`](../xjtu_partial_charge/results/target_audit.csv)
- [`../xjtu_stream/results/matched.csv`](../xjtu_stream/results/matched.csv)
- [`../xjtu_stream/README.md`](../xjtu_stream/README.md)
- [`../xjtu_online/results/comparison.csv`](../xjtu_online/results/comparison.csv)
- [`../xjtu_pooled/TABPFN.md`](../xjtu_pooled/TABPFN.md)
- [`../xjtu_partial_charge/README.md`](../xjtu_partial_charge/README.md)
- [`stack.py`](stack.py)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_frontier/LITERATURE.md)
