# XJTU | Separate or pooled training?

Use the [same test cells](METHOD.md) in three training schemes. The two pooled columns differ in whether the regime label is provided to the estimator.

| Estimator | Separate | Pooled, hidden | Pooled, known |
|---|---:|---:|---:|
| CatBoost | 1.0196 / 0.8915 | 1.0467 / 0.9067 | **0.9942 / 0.8454** |
| HistGB | **1.0284 / 0.8607** | 1.1208 / 0.9660 | 1.0992 / 0.9482 |
| Ridge | **1.4940** / 1.4436 | 1.6391 / **1.3908** | 1.7314 / 1.4876 |
| MLP | 1.2026 / 1.0471 | 1.2512 / 1.0494 | **1.0570 / 0.8918** |
| Validation blend | 1.0099 / 0.8674 | 1.0464 / 0.9079 | **0.9675 / 0.8388** |
| TabPFN v3, up to 2,048 labeled rows | 1.0226 / 0.7828 | 0.9920 / 0.8046 | **0.9279 / 0.7049** |

Providing the regime improves pooled CatBoost, MLP and TabPFN. HistGB does better when fitted separately. Pooling is therefore model dependent. The [TabPFN analysis](TABPFN.md) shows the results for individual regimes.

Fitting a second blend on top of the original separate ensemble gives 0.9388 / 0.7639 versus the original 0.8787 / 0.7542. A validation improvement can reverse on held-out cells. The [pooled physics study](../xjtu_pooled_physics/README.md) expands the candidate set.

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Reproduction

Follow the [experiment commands](METHOD.md) from the repository root.

## Files and provenance

- [`run.py`](run.py)
- [`results/mean_by_regime.csv`](results/mean_by_regime.csv)
- [`results/plan.json`](results/plan.json)
- [`results/paired_intervals.csv`](results/paired_intervals.csv)
- [`results/test_cells.csv`](results/test_cells.csv)
- [`results/comparison.csv`](results/comparison.csv)
- [`results/comparison.png`](results/comparison.png)
- [`results/tabpfn_reference.csv`](results/tabpfn_reference.csv)
- [`results/tabpfn_paired_intervals.csv`](results/tabpfn_paired_intervals.csv)
- [`results/tabpfn_reference.png`](results/tabpfn_reference.png)
- [`results/release_blend_comparison.csv`](results/release_blend_comparison.csv)
- [`add_to_release.py`](add_to_release.py)
- [`results/fixed_budget_comparison.csv`](results/fixed_budget_comparison.csv)
- [`fixed_budget.py`](fixed_budget.py)
- [`audit.py`](audit.py)
- [`check_features.py`](check_features.py)
- [`results/test_predictions.csv.gz`](results/test_predictions.csv.gz)
- [`results/test_by_seed.csv`](results/test_by_seed.csv)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_pooled/README.md)
