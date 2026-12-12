# Training-budget and implementation checks for XJTU

The check used the same batch and starting state for one optimization step. Predictions from the original and local training loops differed by at most 2.8 × 10⁻⁹ in fractional SoH. This check covers one step. Longer optimization paths can diverge.

The budget comparison held the pair split and loss coefficients fixed at α = β = 0.001 and chose epochs on validation data. The separate published-grid analysis is diagnostic because the original hyperparameter search could access test results.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[comparison.csv](comparison.csv) · [native_training_step_check.csv](native_training_step_check.csv) · [previous_blend_diagnostic.csv](previous_blend_diagnostic.csv) · [training_budget_diagnostic.csv](training_budget_diagnostic.csv) · [published_grid_diagnostic.csv](published_grid_diagnostic.csv)

## Reproduction

[refit.py](../../../benchmarks/refit.py) · [Setup and commands](../../../benchmarks/README.md)

## Sources

- [USTC-AI4EEE/PIKAN · main_our_models_optimize_XJTU.py#L120-L143](https://github.com/USTC-AI4EEE/PIKAN/blob/c8087c41e2a31831f9f6518fb03858c38e711bee/main_our_models_optimize_XJTU.py#L120-L143)
- [USTC-AI4EEE/PIKAN · PIKAN_opt_XJTU_results_group_mean.xlsx](https://github.com/USTC-AI4EEE/PIKAN/blob/c8087c41e2a31831f9f6518fb03858c38e711bee/processed_results/results_soh-estimation/PIKAN_opt/PIKAN_opt_XJTU_results_group_mean.xlsx)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/xjtu/batch_improvement/xjtu_batch_report.md)
