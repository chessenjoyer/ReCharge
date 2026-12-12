# XJTU | Selecting a pooled ensemble

Each observation is one completed charge. The target is Wang's capacity divided by 2 Ah. The released inputs summarize voltage and current distributions, slopes, entropies, charge quantities and durations in constant-current and constant-voltage phases. Histories only include the observed prefix. Hold out complete cells before fitting transformations, training estimators or selecting epochs.

## Weight search

1. Produce validation predictions for development cells excluded from training in their fold. Keep the 13 test cells out of this stage.
2. Compare candidate mixtures using the validation objective. Weights are nonnegative and total 100%.
3. For each ordered component pair, find the best transfer in whole percentage points. Apply the best improving move across pairs. Stop once no permitted move improves the score.
4. Freeze the selected components and weights, then refit and evaluate. Compare one common set of weights against separate weights for each known regime.

The search is local. It does not enumerate every possible mixture. [The resulting tables](TABLES.md) also include a pool without physics-informed candidates so that adding these networks can be assessed separately.

## Reproduction

Follow the [experiment commands](README.md) from the repository root.

## Files and provenance

- [`../xjtu_pooled/METHOD.md`](../xjtu_pooled/METHOD.md)
- [`results/liu_epochs.csv`](results/liu_epochs.csv)
- [`../xjtu_pooled/README.md`](../xjtu_pooled/README.md)
- [`blend.py`](blend.py)
- [`results/remove_one.csv`](results/remove_one.csv)
- [`peng_reference.py`](peng_reference.py)
- [`results/peng_pooled_reference.csv`](results/peng_pooled_reference.csv)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_pooled_physics/METHOD.md)
