# Which candidates entered the Peng ensembles?

The greedy blend achieved 0.8828 / 0.7838 across 11 groups. It improved both errors over the single model selected by out-of-fold predictions in six groups. It beat the best published RMSE in four.

The network with both dynamics and direction penalties received zero weight in all groups. The data-only network entered three ensembles and a penalized radial-basis model entered five. Selection frequency is not an isolated estimate of the effect of a loss term.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[peng_tuned_comparison.csv](peng_tuned_comparison.csv) · [peng_tuned_trials.csv](peng_tuned_trials.csv) · [peng_tuned_by_seed.csv](peng_tuned_by_seed.csv)

## Reproduction

[report_peng_tuned.py](../../benchmarks/report_peng_tuned.py) · [Setup and commands](../../benchmarks/README.md)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/architecture_search/peng_tuned_diagnostics.md)
