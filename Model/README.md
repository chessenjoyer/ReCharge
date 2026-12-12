# Model implementations

Start with the [SoH module guide](../soh/README.md) and [training commands](../benchmarks/README.md). [recharge_baseline](recharge_baseline) holds PIKAN preparation utilities, metrics and baselines.

| Task | Code |
|---|---|
| Online charge-curve estimators | [estimators.py](../soh/online/estimators.py) |
| Tabular and physics-informed models | [soh_models.py](../soh/soh_models.py) |
| Online candidates for Peng's split | [tuned_models.py](../soh/peng/tuned_models.py) |
| Refit PIKAN, PINN4SOH and PGKAN from the authors' code | [train_author_soh.py](../benchmarks/train_author_soh.py) |
| Refit IAW-PI-EKAN on the authors' charge window | [refit_chemistry_checkpoints.py](../soh/yohannes/refit_chemistry_checkpoints.py) |

See the [results guide](../processed_results/README.md) for compact configurations and the [notebooks](../Notebooks/README.md#protocols) for comparisons. Earlier configurations are in [selections](../processed_results/selections).

[Original Russian guide](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/Model/README.md)
