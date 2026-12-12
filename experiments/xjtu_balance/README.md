# XJTU | What does the voltage curve add?

A cell can start a charge with substantial energy remaining. Dividing incoming charge by rated capacity then underestimates SoH. Here the estimator uses voltage shape and recent charges to estimate the missing portion. The operating regime is hidden in both experiments.

| Model, regime hidden | Validation | Test |
|---|---:|---:|
| 16 descriptors, networks with smoothing | 1.2839 / 1.0321 | 0.8609 / 0.7244 |
| 16 descriptors, networks with kernel regression | 1.1684 / 0.9017 | 0.8130 / 0.7044 |
| Input charge / nominal capacity | 5.7505 / 4.7774 | 5.7426 / 4.7997 |
| Wear curve and session measurements | 0.7371 / 0.5588 | 0.4008 / 0.3239 |
| Same network with integral reliability | 0.6997 / 0.4971 | 0.3297 / 0.2669 |
| Direct CatBoost on session data | 0.5912 / 0.4097 | 0.3455 / 0.2683 |
| CatBoost voltage correction | 0.5436 / 0.2789 | 0.3126 / 0.1999 |
| Kernel correction blend | 0.5232 / 0.3627 | 0.3001 / 0.2291 |
| **Voltage correction blend** | **0.4886 / 0.2745** | **0.2741 / 0.1896** |

With 16 descriptors and a kernel correction, test RMSE was 0.8130. After adding charge-curve measurements and a voltage correction, the mixture scores 0.2741 / 0.1896. The integral alone scores 5.7426 / 4.7997. The gain depends on seeing the charge from its start. Holding out an entire regime increases validation RMSE from 0.4886 to 1.3222, so the hidden-regime test does not guarantee transfer to an unseen load.

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```powershell
$cache = "experiments/xjtu_partial_charge/cache"
python experiments/xjtu_partial_charge/extract.py --archive "../Battery Dataset.zip"
python -m experiments.xjtu_kernel.experiment --stage select --artifacts ../artifacts
python -m experiments.xjtu_blind_boost.experiment --stage select --artifacts ../artifacts
foreach ($model in "experiment","kernel","observer") {
    python -m "experiments.xjtu_balance.$model" --stage select --artifacts ../artifacts --cache $cache
}
python -m experiments.xjtu_balance.compare --stage select
python -m experiments.xjtu_kernel.experiment --stage score --artifacts ../artifacts
python -m experiments.xjtu_blind_boost.experiment --stage refit --artifacts ../artifacts
foreach ($model in "experiment","kernel","observer") {
    python -m "experiments.xjtu_balance.$model" --stage score --artifacts ../artifacts --cache $cache
}
python -m experiments.xjtu_balance.compare --stage score
python -m experiments.xjtu_balance.audit --artifacts ../artifacts --cache $cache --archive "../Battery Dataset.zip"
python -m experiments.xjtu_balance.transfer --artifacts ../artifacts --cache $cache
python -m experiments.xjtu_balance.plot
```

## Files and provenance

- [`../xjtu_kernel/README.md`](../xjtu_kernel/README.md)
- [`../xjtu_stream/README.md`](../xjtu_stream/README.md)
- [`../xjtu_blind_boost/README.md`](../xjtu_blind_boost/README.md)
- [`observer.py`](observer.py)
- [`experiment.py`](experiment.py)
- [`../xjtu_local/README.md`](../xjtu_local/README.md)
- [`results/comparison.png`](results/comparison.png)
- [`results/comparison.csv`](results/comparison.csv)
- [`results/cells.csv`](results/cells.csv)
- [`results/charge_amount.csv`](results/charge_amount.csv)
- [`results/intervals.csv`](results/intervals.csv)
- [`../xjtu_partial_charge/extract.py`](../xjtu_partial_charge/extract.py)
- [`results/weights.json`](results/weights.json)
- [`results/shape.json`](results/shape.json)
- [`signals.py`](signals.py)
- [`audit.py`](audit.py)
- [`results/audit.csv`](results/audit.csv)
- [`../xjtu_partial_charge/results/target_audit.csv`](../xjtu_partial_charge/results/target_audit.csv)
- [`transfer.py`](transfer.py)
- [`results/transfer.csv`](results/transfer.csv)
- [`results/validation_grid.csv`](results/validation_grid.csv)
- [`compare.py`](compare.py)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/xjtu_balance/README.md)
