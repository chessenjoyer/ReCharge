# Reproducibility checks

[Quick start](GUIDE.md) · [Code map](PYTHON_FILES.md) · [Study design](REVIEW_CORE_ONLINE.md)

| Check | Evidence | Limits |
|---|---|---|
| Ten seeds | [Paired bootstrap](paper/intervals.py) and [tests](tests/test_paper_replication.py) | Reuses saved cell errors. Checks the complete paired design and published intervals. |
| Two-tree control | [Ablation](paper/ablation.py) | Recomputes the weight search from saved validation predictions. Raw-charge checks need the optional cache. |
| XJTU | [Selection](experiments/benchmark26/results/selection.json) and [forecasts](experiments/benchmark26/results/forecasts.json) | Earlier exploration used this test split. |
| CS2 | [Fold choices](experiments/cs2_benchmark/results/choices.json) and [by-cell scores](experiments/cs2_benchmark/results/by_cell.csv) | Four cells, with local fitting. |
| Earlier tables | [Generation](benchmarks/update_blend_readme.py) and [release checks](soh/release/check_documents.py) | Protocol and target differ by study. Archived Word reports remain in Russian. |

The English branch retains the original experiments, frozen prediction files and model identifiers. The [historical review](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/REPOSITORY_REVIEW.md) describes the earlier repository version. The current manuscript focuses on the charge-curve comparison. Replaying a table is independent of rerunning training on raw battery logs.
