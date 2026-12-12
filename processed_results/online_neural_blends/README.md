# Network size and online ensemble selection

LSTM, GRU, Transformer, KAN and PI-KAN used ten observations through the current charge. We doubled the initial budget of roughly 20,000 parameters until two successive increases failed to reduce the geometric mean of validation RMSE and MAPE by 2%. Each blend had at most five components.

Across the 11 Peng groups the result changed from 0.846 / 0.755 to 0.843 / 0.749. Two groups improved on both metrics, two worsened and seven were unchanged. This stopping rule identifies a practical size under this training budget.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[capacity_curves.csv](capacity_curves.csv) · [comparisons.csv](comparisons.csv) · [models.csv](models.csv)

## Reproduction

[peng_online_neural_blends.py](../../benchmarks/peng_online_neural_blends.py) · [report_online_neural_blends.py](../../benchmarks/report_online_neural_blends.py) · [Setup and commands](../../benchmarks/README.md)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/online_neural_blends/README.md)
