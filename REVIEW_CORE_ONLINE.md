# Information available at prediction time

The estimator predicts the current cell's discharge capacity as a fraction of nominal capacity when charging ends. A new cell supplies its own charge history. A discharge label becomes available later for scoring. This experiment does not cover partial-charge inference or remaining life.

| Protocol | Inputs | Development and evaluation |
|---|---|---|
| [XJTU](experiments/benchmark26/README.md) | 92 charge and history features, including temperature | 42 development cells, 3 folds of 28/14 cells, 13 held-out cells |
| [CALCE CS2](experiments/cs2_benchmark/INPUTS.md) | 72 features without temperature | Four outer folds. Each inner fold fits two cells and validates one. The final fit uses three cells. |

## Causal preprocessing

Current integration, voltage and history summaries use data through the current charge. Scaling and model selection use the appropriate training and development cells. The model has no access to the test cell's future extrema or lifetime, its discharge capacity, its ID or its regime. The inclusion of the current charge is essential to the task. Discharge capacity is the reference for scoring and supervised learning.

The XJTU release contains 23,297 records. Incomplete source inputs exclude 151, leaving 17,559 development records and 5,587 test records. The [prefix check](paper/ablation.py) compares history features on truncated and full traces at five points per cell. The full check requires the extracted archives. It tests these transformations, not the upstream creation of the labels.

## Why the subsets matter

In 2C, 3C and R2.5 we evaluate 2,572 records from seven cells with directly measured reference values. In R3, RW and satellite we evaluate 3,015 records from six cells with retrospectively reconstructed targets. We report the two subsets separately because both operating conditions and target construction change. See the [evidence table](experiments/xjtu_evidence/README.md).

CS2 includes 3,937 charge records. The 26 records without complete discharge labels remain available as history and are omitted from scoring. See the [gap analysis](experiments/cs2_benchmark/results/gaps.csv).

## Model choice

Validation predictions determine checkpoints and nonnegative weights. The two-model control was added after the initial comparison. The XJTU test cells had been inspected in earlier experiments. A new prospective test would need a frozen candidate list and additional cells. [Results and limitations](README.md) · [Original review](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/REVIEW_CORE_ONLINE.md)
