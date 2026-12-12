# Preparing the data

Run these commands from the repository root after [installation](../README.md). The preparation scripts use Git to check upstream revisions. Both examples run on CPU.

## XJTU · refit three components

```bash
python -m dataloader.prepare_sources --xjtu-refit artifacts
python -m benchmarks.reproduce --refit-xjtu artifacts
```

The first command places 55 XJTU charging CSV files, the PINN class and supporting utilities from [Wang](https://github.com/wang-fujin/PINN4SOH/tree/cc3cc5053caf38f04e0665f7f88cb109144d035e/data/XJTU%20data) in `artifacts/article_sources`. It also fetches the code, splits and results from [Peng](https://github.com/13927/srl-battery-soh/tree/27306249f439c68c06bdd0f6a8f9fb23cda8aa7b). Repeated runs check existing files against the pinned revisions. Experiments using raw charge curves additionally require the [MAT archive](../experiments/xjtu_partial_charge/README.md).

The second command refits MLP, CatBoost and RBF for five seeds. It combines these predictions with saved TabPFN and Wang PINN4SOH predictions for the same cells using frozen weights. The six regimes share 13 held-out cells in total. The output is `runs/reproduced_xjtu_refit/xjtu/heldout_comparison.csv`. See the [ensemble comparison](../experiments/xjtu_capacity/README.md).

## Liu · Table 7.1

```bash
python dataloader/prepare_sources.py
python -m soh.liu.pikan_table71
```

The first command downloads the pinned Liu checkout into `artifacts/article_sources/`. The second maps cells to cycles in `artifacts/pikan_table71/` and checks any available historical XJTU B1 predictions against the recovered rows. [Cell assignments](../processed_results/full_history/folds.json) · [Experiment guide](../experiments/soh/README.md)

## Other protocols

Peng reads cells from `wang_pinn4soh_full/data` and assignments from `peng_srl_soh`. Yohannes uses the `DataSet` directories in the authors' repository. The [protocol index](../Notebooks/README.md#protocols) lists the loaders and training scripts.

[Original Russian guide](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/dataloader/README.md)
