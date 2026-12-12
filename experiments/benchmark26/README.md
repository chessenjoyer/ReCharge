# XJTU | Current SoH from a completed charge

Can a model estimate the current capacity of a previously unseen cell from signals available at the end of charging? The target is Wang's capacity divided by 2 Ah. The benchmark estimates SoH at that point. It gives no estimate of remaining life.

## Data and split

- Use all 55 cells in six operating regimes. Hold out cells 4 and 8 in each regime and cell 14 in 3C. The remaining 42 cells supply 17,559 scored development observations. Each of three validation folds uses 28 cells for fitting and 14 for validation.
- Of 23,297 released observations, 151 lack usable inputs. No discharge-capacity threshold determines inclusion. The 13 test cells supply 5,587 scored observations. Their histories also include 995 earlier positions without a score. Three matched records use the previous charge measurement with a missing-value flag. Scaling is fitted on each fold's training cells.
- Compute 92 inputs from the first charge stage and the history available through that charge. These include the integral of positive current by trapezoidal integration, voltage, temperature, timing and age in units of 500 records. No cell ID, regime label, future extrema or measured discharge capacity enters the estimator.
- For 2C, 3C and R2.5 the reference is directly measured. For R3, RW and satellite the reference is reconstructed retrospectively from diagnostic measurements. The [evidence audit](../xjtu_evidence/README.md) reports the subsets separately.

## Choosing the estimator

Validation uses seed 42. For the sequence models, check epochs 10 through 200 at ten-epoch intervals. BalanceNetwork uses checkpoints at 60, 120 and 240 epochs. Select up to three components with nonnegative weights summing to one on a 0.01 grid. The objective is mean validation cell RMSE. Lock the choices before refitting on all 42 development cells.

| Component | Original | Expanded | Role |
|---|---:|---:|---|
| CatBoost `balance_rmse` | 58% | 52% | Correct a charge estimate using recent charge maxima |
| CatBoost `cyclic_rmse` | 25% | 17% | Learn a correction using the charge profile |
| BalanceNetwork, epoch 240 | 17% | 0% | Learn a charge-balance correction |
| SE-CNN-LSTM, epoch 130 | 0% | 31% | Model a sequence of ten charges |

## Results

Each pair is **RMSE in SoH percentage points / MAPE in percent**. For each of five refits (seeds 0–4), average cell scores within a regime. Take the median across seeds for each regime, then average the six regimes equally. The paired track uses 15,272 adjacent training pairs covering 17,341 distinct development rows. Shared endpoints can occur twice. The test cells stay the same.

| Method | Training | Epoch | Validation | Test | From charge 10 | Measured subset |
| --- | --- | --- | --- | --- | --- | --- |
| Original ReCharge | all | — | 0.2845 / 0.1828 | 0.1711 / 0.1202 | 0.1538 / 0.1139 | 0.1236 / 0.0815 |
| History CatBoost | all | — | 0.2982 / 0.1881 | 0.1802 / 0.1256 | 0.1631 / 0.1194 | 0.1322 / 0.0870 |
| BalanceNetwork at 240 | all | 240 | 0.3433 / 0.2242 | 0.2170 / 0.1538 | 0.1912 / 0.1431 | 0.1430 / 0.0978 |
| Profile CatBoost | all | — | 0.3559 / 0.2368 | 0.2261 / 0.1694 | 0.2103 / 0.1628 | 0.1343 / 0.0947 |
| CCT-Net | all | 190 | 0.3577 / 0.2491 | 0.1866 / 0.1297 | 0.1583 / 0.1215 | 0.1954 / 0.1231 |
| CNN–Transformer | all | 200 | 0.3719 / 0.2590 | 0.1918 / 0.1394 | 0.1680 / 0.1311 | 0.1877 / 0.1284 |
| SE-CNN-LSTM | all | 130 | 0.3636 / 0.2529 | 0.2033 / 0.1507 | 0.1765 / 0.1421 | 0.2193 / 0.1594 |
| SC-PINN | all | 190 | 0.3880 / 0.2772 | 0.2008 / 0.1508 | 0.1812 / 0.1435 | 0.1921 / 0.1412 |
| GRU | all | 200 | 0.3682 / 0.2663 | 0.2077 / 0.1540 | 0.1841 / 0.1452 | 0.1967 / 0.1448 |
| ReCharge on pairs | pairs | — | 0.2866 / 0.1842 | 0.1786 / 0.1214 | 0.1553 / 0.1138 | 0.1195 / 0.0788 |
| PGKAN | pairs | 140 | 0.4392 / 0.3272 | 0.2755 / 0.2047 | 0.2477 / 0.1937 | 0.2181 / 0.1785 |
| PIKAN_opt | pairs | 190 | 0.4183 / 0.3141 | 0.2574 / 0.1911 | 0.2285 / 0.1791 | 0.2115 / 0.1662 |
| IAW-PI-EKAN | pairs | 180 | 0.7799 / 0.4827 | 0.4888 / 0.3377 | 0.4522 / 0.3248 | 0.3397 / 0.2689 |
| PINN4SOH | pairs | 170 | 1.0976 / 0.8643 | 1.0356 / 0.7979 | 1.0345 / 0.7999 | 1.0118 / 0.7994 |
| Expanded ReCharge | all | — | 0.2688 / 0.1800 | 0.1558 / 0.1111 | 0.1380 / 0.1046 | 0.1283 / 0.0891 |

The final two columns restrict scoring to 5,470 observations from the tenth available record onward and to the directly measured regimes, respectively. All six regimes contribute to training in both checks.

### Regime breakdown

| Regime | Original ReCharge | Expanded | CCT-Net |
|---|---:|---:|---:|
| 2C | **0.0902 / 0.0707** | 0.0982 / 0.0790 | 0.2196 / 0.1195 |
| 3C | **0.0874 / 0.0597** | 0.1027 / 0.0778 | 0.1553 / 0.1224 |
| R2.5 | 0.1932 / 0.1141 | **0.1840 / 0.1106** | 0.2112 / 0.1274 |
| R3 | 0.1228 / 0.1045 | **0.1084 / 0.0899** | 0.1270 / 0.1027 |
| RW | 0.2454 / 0.1814 | 0.2143 / **0.1552** | **0.2126** / 0.1685 |
| satellite | 0.2874 / 0.1909 | 0.2274 / 0.1540 | **0.1937 / 0.1376** |
| Mean | 0.1711 / 0.1202 | **0.1558 / 0.1111** | 0.1866 / 0.1297 |

The expanded ensemble lowers average RMSE from 0.1711 to 0.1558. The original model remains more accurate in 2C and 3C. CCT-Net has lower RMSE in RW and satellite. These are local adaptations of published architectures using a common feature budget. Earlier experiments examined these test cells, so the results support a retrospective comparison.

The expanded model lowered mean RMSE in each of the five runs and median RMSE on 9 of 13 cells relative to the original ensemble. A [paired bootstrap](results/paired.csv) resampled whole cells within regimes 10,000 times, preserving all five seeds. The interval for expanded minus original RMSE runs from −0.0226 to −0.0101 percentage points. It conditions on saved predictions and has no multiple-comparison adjustment.

### Transfer to CALCE CX2

For transfer, refit on the same 42 XJTU development cells using 72 shared features without temperature channels. Keep the validation-selected weights and epoch 130. The local controls train on CX2 development cells.

| Test conditions | Scored charges | Local CatBoost | Local BalanceNetwork | Expanded, trained on XJTU |
|---|---:|---:|---:|---:|
| CX2_35 and CX2_38, 0.5C and 1C | 3 746 | 3.4390 / 4.8283 | **1.0203 / 1.3200** | 5.0811 / 7.1340 |
| CX2_8 and CX2_4, load and temperature shift | 3 154 | **8.3391 / 9.4041** | 10.5716 / 11.0611 | 19.9578 / 13.8094 |
| Same pair with capped integration intervals | 3 154 | **8.2628 / 9.3778** | 10.6215 / 11.1416 | 11.1492 / 13.4238 |

On the second pair, splitting by recording session changes the transfer result materially. A model fitted on XJTU alone performs worse than a locally fitted tree in both settings. See [the long holdout](../long_holdout/README.md) and [the shifted conditions](../cx2_shift/README.md).

## Reference implementations

[PGKAN](https://github.com/USTC-AI4EEE/PGKAN/tree/ab77ef14edc4b0c4cafa65771b834950a4292fb4) uses 92 inputs here, L1 loss, a second-order polynomial and batches of 1,024 pairs. The [two-step numerical check](check_pgkan.py) validates local calculations. It cannot establish equality across entire training runs. [SC-PINN](https://doi.org/10.3390/batteries12100414) and its unpenalized GRU control share their sequence encoder. See [the convolutional baselines](../xjtu_paper26/README.md) and [paired comparison](../online_challenge/README.md) for the other models.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

### Replay stored scores and checks

```bash
python -m pip install -c constraints-replay.txt -e ".[test]"
python -m experiments.benchmark26.score --check
python -m experiments.benchmark26.transfer check
python -m experiments.benchmark26.sessions check
python -m pytest -q experiments/benchmark26 experiments/xjtu_paper26 experiments/long_holdout experiments/cx2_shift
```

### Optional CX2 transfer refit after preparing the two CX2 datasets

Prepare XJTU and the two CX2 input directories `runs/cx2_data` and `runs/cx2_raw_shift`. Use empty output directories. The independent-session scorer reads the published CX2_8 predictions. Its `--out` argument changes only the source of the new CX2_4 predictions.

```bash
python -m experiments.benchmark26.transfer predict --shift runs/cx2_raw_shift --out runs/transfer26
python -m experiments.benchmark26.transfer score --out runs/transfer26
python -m experiments.benchmark26.sessions predict --out runs/sessions26
python -m experiments.benchmark26.sessions score --out runs/sessions26
```

### Optional XJTU training with upstream code, charge data and previously fitted components

Download the [XJTU archive](https://doi.org/10.5281/zenodo.10963339). These commands refit six additional models. They reuse stored predictions for the earlier ReCharge and physics-informed models, whose separate training commands appear in [the paired comparison](../online_challenge/README.md). A new GPU run can differ numerically from the saved results.

```bash
git clone https://github.com/USTC-AI4EEE/PGKAN.git ../artifacts/article_sources/upstream_pgkan
git -C ../artifacts/article_sources/upstream_pgkan checkout ab77ef14edc4b0c4cafa65771b834950a4292fb4
python -m experiments.xjtu_frontier.run_charge extract --archive "Battery Dataset.zip"
python -m experiments.benchmark26.check_pgkan
python -m experiments.benchmark26.train pgkan
python -m experiments.benchmark26.train sc_pinn
python -m experiments.benchmark26.train gru
python -m experiments.xjtu_paper26.run --data Data/cache/frontier --out runs/paper26
python -m experiments.benchmark26.selection --root runs/benchmark26 --cnn runs/paper26 --out runs/benchmark26
python -m experiments.benchmark26.score --root runs/benchmark26 --cnn runs/paper26 --out runs/benchmark26
```

## Files and provenance

- [`protocol.json`](protocol.json)
- [`results/selection.json`](results/selection.json)
- [`results/forecasts.json`](results/forecasts.json)
- [`results/summary.csv`](results/summary.csv)
- [`results/by_group.csv`](results/by_group.csv)
- [`results/by_cell.csv`](results/by_cell.csv)
- [`../../REVIEW_CORE_ONLINE.md`](../../REVIEW_CORE_ONLINE.md)
- [`results/from_tenth.csv`](results/from_tenth.csv)
- [`selection.py`](selection.py)
- [`results/regimes.png`](results/regimes.png)
- [`results/paired.csv`](results/paired.csv)
- [`results/differences.png`](results/differences.png)
- [`sequence.py`](sequence.py)
- [`results/sessions/summary.csv`](results/sessions/summary.csv)
- [`results/transfer/summary.csv`](results/transfer/summary.csv)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/benchmark26/README.md)
