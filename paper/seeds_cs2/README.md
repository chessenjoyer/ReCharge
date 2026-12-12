# CALCE CS2 · additional training runs

The experiment varies the training seed with the outer split, inputs, hyperparameters, epoch and ensemble weights held fixed. The four recipes come from the original inner validation predictions in [ReCharge](https://github.com/chessenjoyer/ReCharge/tree/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/cs2_benchmark). The holdout changes from one fold to the next. Neither blend receives discharge measurements from the held-out cell.

| Held out | Network | Epoch | Tree blend | Expanded blend |
|---|---|---:|---|---|
| CS2_35 | CCT-Net | 200 | .45 / .55 | .40 / .46 / .14 |
| CS2_36 | SE-CNN-LSTM | 180 | .41 / .59 | .41 / .54 / .05 |
| CS2_37 | SE-CNN-LSTM | 200 | .61 / .39 | .60 / .36 / .04 |
| CS2_38 | CCT-Net | 200 | .41 / .59 | .37 / .48 / .15 |

Weights follow the column order `balance_rmse`, `cyclic_rmse`, then the network where applicable. Both blends use the same tree predictions within a seed and fold.

## Running the experiment

Run from the root of this branch. Use Python 3.12. For a replication on NVIDIA hardware, install the matching CUDA build of PyTorch. The original source tables must be obtained from [CALCE](https://calce.umd.edu/battery-data).

```bash
python -m pip install -c constraints-replay.txt -e ".[test,ncm]" python-calamine==0.5.4
python -m experiments.cs2_benchmark.prepare
python -m experiments.cs2_benchmark.compare --data runs/cs2_data
python -B paper/seeds_cs2/cs2_seeds.py --repo . --data runs/cs2_data --out runs/cs2_runs
```

The script verifies the two CS2 input tables against their published hashes. By default it retrains seed 0 for comparison, then seeds 5 through 9. To retrain every seed, add `--seeds 0 1 2 3 4 5 6 7 8 9` and specify a fresh output directory. Previously published forecasts for seeds 0 through 4 are retained once each in the score table. Repeated runs of these seeds are checks, not additional observations. Different hardware may change numerical results.

## Output files

- `seed0_check.csv` records the maximum absolute difference in SoH percentage points between each repeated component and its archived predictions.
- `scores.csv` gives one RMSE in SoH percentage points and one MAPE in percent per held-out cell, training seed and blend. Scores use all 3,911 labeled charges.
- `by_seed.csv` averages each metric over the four cells with equal cell weights. The reported point estimate is the median of those seed averages.
- `predictions.csv.gz` includes all 3,937 charge records per seed, including 26 charges without discharge labels. Predictions are fractions of nominal capacity. Match to source labels on `cell` and `original_row` (called `row` in the input tables).
- `fits/` contains the repeated component predictions. `run.json` records library versions, hardware and checksums for the script and frozen recipes.

The ten seeds describe training variability on four given cells. Each cell appears once per seed. Statistical comparisons should preserve the pairing between the two blends at the cell and seed level.
