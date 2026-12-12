# Additional XJTU training runs

This branch includes the forecasts from [the reference checkout](https://github.com/chessenjoyer/ReCharge/tree/0baa3b1e9081daaa4741626c47b16d2bb805ec96). Download [Battery Dataset.zip](https://doi.org/10.5281/zenodo.10963339). The reference run used Python 3.12.14, the versions in `constraints-replay.txt`, and the CUDA 12.8 build of PyTorch 2.11.0. The SE-CNN-LSTM ran on an NVIDIA GeForce RTX 4060 Laptop GPU. CatBoost used three CPU threads.

Run the following commands in the repository root. Set the archive path to your copy. Training requires CUDA. Use a fresh output directory for each run.

```bash
python -m experiments.xjtu_frontier.run_charge extract --archive "/path/to/Battery Dataset.zip" --data runs/cache
python -B paper/seeds_xjtu/refit.py --repo . --charge-cache runs/cache --out runs/additional
python -B paper/seeds_xjtu/combine_runs.py --repo . --run runs/additional
```

The two residual CatBoost models and one SE-CNN-LSTM use the original 42 training cells. Weights remain fixed at 0.72/0.28 for the trees and 0.52/0.17/0.31 for the expanded blend. The neural checkpoint is epoch 130. The validation data and test outcomes have no role in selecting new hyperparameters. These runs quantify variation from initialization conditional on the original cell split.

The training script writes forecasts before reading the outcomes of the 13 test cells. Its `by_cell.csv` includes the replication of seed 0 and five additional initializations. The combination script compares each stored component of the replication to the original seed 0. It uses the previously released seeds 0–4 once and the new seeds 5–9 once. It reconstructs both blends from the saved decimal component columns in double precision for every seed, as in the original evaluation. The final `by_cell_10.csv` has 260 rows (13 cells × 10 seeds × 2 models). RMSE is in percentage points, MAPE in percent.

The reported estimator takes the mean of cell errors within each regime and seed, the median across seeds within each regime, then the equal-weight mean across six regimes. The per-run summaries in `by_seed.csv` are diagnostics only.
