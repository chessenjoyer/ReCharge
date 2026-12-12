# Adding TabM to the Peng ensembles

TabM shares weight matrices across several MLP branches and averages the branch estimates at inference. The experiment compared greedy and cell-based blending on the original development folds.

The cell-based blend on R2.5 improved from 0.979 / 0.900 to 0.824 / 0.706. On HUST a 53.5% TabM weight increased RMSE from 1.611 to 1.665. Both searches retained the earlier MIT model. TabM alone improved both errors over the previous single model on four of eleven groups.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[summary.csv](summary.csv)

## Reproduction

[peng_tabm.py](../../benchmarks/peng_tabm.py) · [Setup and commands](../../benchmarks/README.md)

## Sources

- [proceedings.iclr.cc](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html)
- [yandex-research/tabm](https://github.com/yandex-research/tabm)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_tabm/README.md)
