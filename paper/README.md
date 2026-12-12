# When Does a Sequence Model Improve Cross-Cell Battery Health Estimation?

**Vladislav Kiselev** · Research manuscript · [Results and interval plot](../README.md)

The main comparison evaluates every method on seeds 0–4. A separate repeatability study adds seeds 5–9 for B (two CatBoost corrections) and H (those corrections plus a sequence network). The seed-0 replication counts once. The original prediction files are from [revision 0baa3b1e](https://github.com/chessenjoyer/ReCharge/tree/0baa3b1e9081daaa4741626c47b16d2bb805ec96).

## Start with the cell scores

From the repository root, run these commands with Python 3.12.

```bash
python -m pip install -c constraints-replay.txt numpy pandas
python paper/intervals.py --check
python paper/ablation.py .
```

The first script verifies the 260 [XJTU](seeds_xjtu/by_cell_10.csv) and 80 [CS2](seeds_cs2/scores.csv) cell–seed–model scores against the [interval table](intervals.csv). The second reselects the two CatBoost weights on out-of-fold predictions, then computes paired errors on the original five XJTU seeds. It writes to `runs/paper/`. Supply `--charge-cache runs/cache` to include the integrated-charge baseline and prefix checks. The [stored ablation](ablation.csv) includes these extra columns.

## How to read the intervals

Compute RMSE in SoH percentage points and MAPE in percent over each cell's labeled charges. Average the cells within each regime and seed, take the median over seeds within each regime, then weight regimes equally. CS2 uses one block with four held-out cells. A negative H − B difference favors the neural extension.

The percentile intervals enumerate ordered samples of whole cells with replacement within each block. The two predictors and all seeds stay paired. This gives 27,648 draws for all XJTU regimes and 256 for CS2. The intervals condition on the trained models. They omit uncertainty from selecting models, changing the training cells or moving to a new operating regime.

`first5`, `second5` and `estimate` correspond to seeds 0–4, 5–9 and 0–9. The seed summaries describe variability across fits. `wins` counts seeds where H had the smaller error for that cohort and metric. It is the same on all three rows for that comparison.

## Refit or inspect the wider comparison

[Environment and checks](../GUIDE.md) · [XJTU refits](seeds_xjtu/README.md) · [CS2 refits](seeds_cs2/README.md) · [Five-seed XJTU](../experiments/benchmark26/README.md) · [Five-seed CS2](../experiments/cs2_benchmark/README.md)

Use separate output directories for new fits. To recompute intervals for replacement scores, use a copy of this folder and replace the two input tables there. The five-seed consistency checks assume the original saved predictions. Exact reruns can differ across GPU and library versions.

```bash
python -m pip install -e ".[plots]"
python paper/figures.py .
python paper/plot_intervals.py
```

The figure scripts produce the five-seed XJTU and CS2 gap plots under `runs/paper/` and the ten-seed [paired interval plot](paired.png) in this directory.
