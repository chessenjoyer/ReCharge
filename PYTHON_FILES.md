# Reading the research code

Follow a charge from the raw signal through selection and scoring. Run commands from the [repository root](GUIDE.md).

| Question | Entry points |
|---|---|
| What does the estimator see? | [Charge extraction](soh/online/charge.py) and [history features](soh/online/features.py) |
| Which cells belong to each split? | [XJTU design](experiments/benchmark26/protocol.py) and [CS2 folds](experiments/cs2_benchmark/design.py) |
| How are the estimates fitted? | [Corrections](soh/online/estimators.py), [sequence training](experiments/benchmark26/sequence.py) and [CNN models](experiments/xjtu_paper26/README.md) |
| How are the weights chosen? | [Shared selection](soh/online/selection.py), [XJTU candidates](experiments/benchmark26/selection.py) and [the two-tree control](paper/ablation.py) |
| Where are the scores computed? | [XJTU](experiments/benchmark26/score.py), [CS2](experiments/cs2_benchmark/compare.py) and [paired cell intervals](paper/intervals.py) |
| How are extra seeds fitted? | [XJTU refit](paper/seeds_xjtu/refit.py), [XJTU merge and checks](paper/seeds_xjtu/combine_runs.py) and [CS2 refit](paper/seeds_cs2/cs2_seeds.py) |
| How are figures produced? | [Manuscript plots](paper/figures.py) and [paired differences](paper/plot_intervals.py) |

The [CLI](recharge/__main__.py) also supports earlier benchmark recipes. See [model modules](Model/README.md), [loaders](dataloader/README.md), [shared code](soh/README.md) and [notebooks](Notebooks/README.md) for those experiments. The [previous file index](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/PYTHON_FILES.md) is in Russian.
