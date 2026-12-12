# Cross-study controls and matched splits

The matched Liu experiment uses ten model variants on 68,158 rows. Peng uses 68,119 rows under a separate selection rule. Match by cell, original row and target before drawing comparisons.

Peng and Liu average errors by cell within a group. The Peng summary then takes medians over five contexts. The Yohannes evaluation pools cycles. For the matched online blend the mean was 0.9809 / 0.8896. This is separate from the tuned Peng search.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[matched_modes.csv](matched_modes.csv) · [matched_weights.csv](matched_weights.csv) · [controls.csv](controls.csv) · [online_authors.csv](online_authors.csv) · [peng_article_refit.csv](peng_article_refit.csv)

## Reproduction

[full_run.py](../../benchmarks/full_run.py) · [compare_online_authors.py](../../benchmarks/compare_online_authors.py) · [Setup and commands](../../benchmarks/README.md)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/full_suite/README.md)
