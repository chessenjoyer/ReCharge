# XJTU | Match the available information before comparing methods

## Paired samples and full charge measurements

Use 92 features and the same adjacent pairs as the physics-informed baselines. ReCharge scores 0.1786 / 0.1214 against 0.2574 / 0.1911 for PIKAN_opt, a 30.6% reduction in mean RMSE. Restricting the training rows matters because isolated observations cannot form an adjacent pair.

| Regime | Test cells | PIKAN_opt | ReCharge on pairs | RMSE change |
|---|---:|---:|---:|---:|
| 2C | 2 | 0.1632 / 0.1327 | **0.0869 / 0.0697** | −46.7% |
| 3C | 3 | 0.2221 / 0.1987 | **0.0798 / 0.0559** | −64.1% |
| R2.5 | 2 | 0.2491 / 0.1673 | **0.1917 / 0.1108** | −23.0% |
| R3 | 2 | 0.1720 / 0.1290 | **0.1226 / 0.1011** | −28.7% |
| RW | 2 | 0.4074 / 0.2905 | **0.2473 / 0.1860** | −39.3% |
| satellite | 2 | **0.3304** / 0.2287 | 0.3435 / **0.2049** | +4.0% |
| Six-regime mean | 13 | 0.2574 / 0.1911 | **0.1786 / 0.1214** | **−30.6%** |

## Released descriptors and their history

The separate Peng comparison starts from 16 released descriptors. The filtered ensemble scores 0.7430 / 0.6249. The mean of the six published minimum RMSE values is 0.8602. Those minima can correspond to different algorithms. The relevant comparison is within each input budget. Earlier runs had already examined these test cells.

| Regime | Peng model | Published RMSE | Local refit | ReCharge with filters |
|---|---|---:|---:|---:|
| 2C | GBDT history | 0.830 | 0.8345 / 0.6437 | **0.7554 / 0.5788** |
| 3C | TabPFN raw | 0.780 | **0.7816 / 0.6592** | 1.0055 / 0.9263 |
| R2.5 | GBDT raw | 0.841 | 0.8470 / 0.6899 | **0.6879 / 0.5765** |
| R3 | GBDT SRL | 1.177 | 1.1586 / 1.0276 | **0.4585 / 0.4106** |
| RW | TabPFN raw | 0.607 | **0.6016 / 0.5271** | 0.6295 / 0.5472 |
| satellite | TabPFN history | 0.926 | 0.9255 / 0.7886 | **0.9212 / 0.7101** |
| Mean | 6 regimes | 0.8602 | 0.8581 / 0.7227 | **0.7430 / 0.6249** |

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```bash
python -m experiments.online_challenge.compare
python -m experiments.online_challenge.sensitivity
python -m experiments.online_challenge.measured --replay experiments/online_challenge/measured_results --out runs/measured_check
python -m experiments.online_challenge.nested --replay experiments/online_challenge/nested_results --out runs/nested_check
python -m pytest -q experiments/online_challenge experiments/charge_pinn experiments/charge_transfer experiments/external_holdout
```

```bash
python -m experiments.xjtu_frontier.run_charge extract --archive "Battery Dataset.zip"
python -m experiments.online_challenge.audit_raw --archive "Battery Dataset.zip"
python -m experiments.charge_pinn.run wang --data Data/cache/frontier --out runs/physics
python -m experiments.charge_pinn.run liu --data Data/cache/frontier --out runs/physics
python -m experiments.charge_pinn.yohannes --data Data/cache/frontier --out runs/physics/yohannes
python -m experiments.charge_pinn.score runs/physics/wang runs/physics/liu runs/physics/yohannes
python -m experiments.online_challenge.common --sources ../artifacts/article_sources
python -m experiments.online_challenge.pairs
python -m experiments.online_challenge.compare --folder runs/online_challenge --networks runs/physics
python -m experiments.online_challenge.measured
python -m experiments.online_challenge.nested
python -m experiments.online_challenge.peng --sources ../artifacts/article_sources
python -m experiments.online_challenge.tabpfn --sources ../artifacts/article_sources --device cuda --out runs/isolated_cuda --seeds 0 1 2 3 4
python -m experiments.online_challenge.paper_check --sources ../artifacts/article_sources --five --pred runs/isolated_cuda --out runs/peng_refit
```

## Files and provenance

- [`results/scoreboard.csv`](results/scoreboard.csv)
- [`results/by_group.csv`](results/by_group.csv)
- [`results/by_cell.csv`](results/by_cell.csv)
- [`results/paired.csv`](results/paired.csv)
- [`../charge_pinn/README.md`](../charge_pinn/README.md)
- [`results/paired_xjtu.png`](results/paired_xjtu.png)
- [`results/sensitivity.csv`](results/sensitivity.csv)
- [`sensitivity.py`](sensitivity.py)
- [`../xjtu_balance/results/plan.json`](../xjtu_balance/results/plan.json)
- [`pairs.py`](pairs.py)
- [`../../soh/online/selection.py`](../../soh/online/selection.py)
- [`predictions/pair_plan.json`](predictions/pair_plan.json)
- [`compare.py`](compare.py)
- [`../xjtu_frontier/README.md`](../xjtu_frontier/README.md)
- [`nested_results/summary.csv`](nested_results/summary.csv)
- [`audit_raw.py`](audit_raw.py)
- [`results/charge_audit.csv`](results/charge_audit.csv)
- [`measured_results/summary.csv`](measured_results/summary.csv)
- [`peng_results/paper_winners.csv`](peng_results/paper_winners.csv)
- [`../online_comparisons/README.md`](../online_comparisons/README.md)
- [`../external_holdout/README.md`](../external_holdout/README.md)
- [`../charge_transfer/README.md`](../charge_transfer/README.md)
- [`../../README.md`](../../README.md)
- [`../../soh/constants.py`](../../soh/constants.py)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/online_challenge/README.md)
