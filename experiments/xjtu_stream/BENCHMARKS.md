# XJTU | Which published scores belong beside the stream benchmark?

Of the reviewed papers, [Peng, Wang and Zhang, Table 10](https://doi.org/10.3390/en19204805) supports a comparison on all six regimes with these test cells. The mean reported minimum RMSE is 0.8602 percentage points. The [separate capped models](README.md) score 0.8084. Training features and selection rules still differ.

## Why other published estimates need separate rows

- [Tanveer and Kim, SAGE](https://doi.org/10.3390/math14234424) adapt across datasets with three labeled target cells through 10% capacity loss.
- [Chen et al., Reference Selection](https://doi.org/10.3390/wevj17110582) train on batch 3 and test on eight batch-4 cells. They use discharge fragments and report MAE over cell and current combinations.
- [Zhang et al., SE-CNN-LSTM](https://doi.org/10.3390/wevj17100509) use 2C alone and test cells 1, 3 and 7. The present split tests 4 and 8.

For a matched-input neural comparison see [the charge-curve benchmark](../benchmark26/README.md). Its raw measurements go beyond the 16 released descriptors used here.

## Reproduction

Follow the [experiment commands](README.md) from the repository root.

## Files and provenance

- [`results/matched.csv`](results/matched.csv)
- [`../xjtu_pooled/results/plan.json`](../xjtu_pooled/results/plan.json)
- [`../xjtu_partial_charge/README.md`](../xjtu_partial_charge/README.md)
- [`../xjtu_frontier/LITERATURE.md`](../xjtu_frontier/LITERATURE.md)
- [`../xjtu_partial_charge/results/target_audit.csv`](../xjtu_partial_charge/results/target_audit.csv)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_stream/BENCHMARKS.md)
