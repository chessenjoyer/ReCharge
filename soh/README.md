# SoH models and validation

The models estimate capacity as a fraction of nominal capacity. A prediction of 0.85 corresponds to 85% SoH. Use the [benchmark commands](../benchmarks/README.md) to run experiments or [notebooks](../Notebooks/README.md) to inspect saved results.

## Code map

| Task | Entry point |
|---|---|
| Paths, splits, seeds and settings | [constants.py](constants.py) |
| Extract charge windows and compute features | [online/charge.py](online/charge.py) · [online/features.py](online/features.py) |
| Fit and select online estimators | [online/estimators.py](online/estimators.py) · [online/selection.py](online/selection.py) |
| Load Peng data and select candidates | [peng/data.py](peng/data.py) · [peng/selection.py](peng/selection.py) |
| Build per-cell sequences and choose network width | [sequence_models.py](sequence_models.py) |
| Compute errors by cell and group | [metrics.py](metrics.py) |
| Train and verify saved configurations | [release/refit.py](release/refit.py) · [release/refit_liu.py](release/refit_liu.py) |
| Inspect Liu's retrospective history features | [liu/pikan_full_history_profiles.py](liu/pikan_full_history_profiles.py) |
| Inspect the CatBoost prediction filter on XJTU-RW | [xjtu/xjtu_rw_filter_blend_audit.py](xjtu/xjtu_rw_filter_blend_audit.py) |
| Train Yohannes models by regime | [Tabular models](yohannes/xjtu_ncm_regimes.py) · [Transformer](yohannes/xjtu_physics_matched.py) |

## Input availability

Online models can use records up to the estimation time. For [Peng's Pipeline B](https://github.com/13927/srl-battery-soh/blob/27306249f439c68c06bdd0f6a8f9fb23cda8aa7b/experiments/bexp50_linear_baseline.py#L95-L135), the minimum and maximum of each of the 16 charging features come from training cells. Apply these scales to held-out cells. A separate input is the zero-based record index divided by 200. The raw, self-referenced and history variants have 17, 33 and 81 inputs respectively. Sequence models use windows within a cell, padding short histories with the first record.

Offline models can use the full cell history, including later records. Their scores describe retrospective reconstruction. The [data guide](../Data/README.md) lists cell types and test assignments.

## How weights are chosen

An ensemble is a weighted average of predictions. For example, the archived Liu online run for TJU B3 uses 51% PI-KAN and 49% GRU. Widths 311 and 73 describe hidden layers. See the [saved weights and scores](../processed_results/online_neural_blends/comparisons.csv).

**Charge-curve benchmark.** The [online selector](online/selection.py) chooses a network checkpoint using predictions on held-out development cells. It evaluates all triples of the remaining candidates on a 0.01 weight grid. Zero weights allow smaller ensembles. The objective is mean RMSE across validation cells.

**Peng's neural ensembles.** Three folds hold out whole development cells. The resulting out-of-fold predictions cover each cell without fitting on its rows. [Weight fitting](blend_selection.py) minimizes a regularized squared error with equal influence per cell. It omits each development cell in turn, averages the resulting weights and refits the five highest-weight candidates if needed. This optimization uses continuous weights.

The [selection script](../benchmarks/peng_online_neural_blends.py) compares the existing ensemble, new networks alone and a mixed ensemble using the geometric mean of cell-averaged RMSE and MAPE. Two TabM heads count as two components. Weights are fixed before scoring five test runs.

**Zhao, archived Liu and Yohannes online.** Zhao and Liu use out-of-fold predictions. Yohannes uses separate validation cells for each input setting. The [greedy selector](blend_selection.py) starts with the best single model by geometric mean of RMSE and MAPE. It tries adding each remaining model in one-percentage-point increments, shrinking existing weights proportionally. Adding 20% to a 60/40 mix gives 48/32/20. It compares the two errors relative to a baseline, usually Ridge, and stops when the score stops improving or the ensemble reaches five models.

**Other comparisons.** Paired Peng evaluations against refitted Liu and Wang models reuse fixed Peng weights on matched cycles. The [similarity experiment](../benchmarks/peng_followup_neural_blends.py) also selects smoothing on validation data. Offline recipes vary by group. See the saved configurations for [Liu](../processed_results/final_replay/refit_protocol.json) and [Yohannes](../processed_results/pi_ekan/ncm_compact_selection.json).

[Original Russian guide](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/soh/README.md)
