# CALCE CS2 | Source code and architectural changes

Seven published approaches and two neural controls are compared on the [same four cells](README.md). The common input is a vector of 72 features per charge. Sequence models use ten charges. These changes separate the comparison on CS2 from the numbers reported by each paper.

## Implementations adapted from author code

| Paper and key | Archive and folder | Adaptation |
|---|---|---|
| `wang` · [Wang, PINN4SOH](https://doi.org/10.1038/s41467-024-48779-z) | [`wang_pinn4soh_full`](https://github.com/wang-fujin/PINN4SOH/archive/cc3cc5053caf38f04e0665f7f88cb109144d035e.zip) | Estimator and dynamics inputs increase from 17 and 35 to 72 and 145. |
| `liu` · [Liu, PIKAN](https://doi.org/10.1016/j.est.2026.120860) | [`upstream_pikan`](https://github.com/USTC-AI4EEE/PIKAN/archive/c8087c41e2a31831f9f6518fb03858c38e711bee.zip) | PIKAN_opt uses dimensions 72 and 144. Loss coefficients are fixed before training. |
| `pgkan` · [Zhao, PGKAN](https://doi.org/10.1016/j.est.2026.124768) | [`upstream_pgkan`](https://github.com/USTC-AI4EEE/PGKAN/archive/ab77ef14edc4b0c4cafa65771b834950a4292fb4.zip) | L1 with a quadratic polynomial. Use 72 inputs and 1,024 pairs per batch. |
| `yohannes` · [Yohannes, IAW-PI-EKAN](https://doi.org/10.1016/j.egyai.2026.100928) | [`upstream_pi_ekan`](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH/archive/refs/heads/main.zip) | Use the entire charge, dimensions 72 and 145 and a maximum of 200 epochs. |

Place each extracted source tree under its indicated folder name. The loader checks the source version. Use the specified snapshot when a repository's default branch has changed.

## Implementations based on papers

- [Liang, CCT-Net](https://doi.org/10.1016/j.est.2026.124183) uses a CNN–Transformer with CBAM. The plain control removes CBAM. We replaced the original end-of-charge statistics and could not verify all hyperparameters in Table 4.
- [Zhang, SE-CNN-LSTM](https://doi.org/10.3390/wevj17100509) uses channel attention and 72 inputs in place of four. The run also saves a fixed epoch-130 prediction.
- [Wang, SC-PINN](https://doi.org/10.3390/batteries12100414) uses 71 GRU inputs and supplies age separately. The control removes the dynamics and direction penalties.

The published-code variants use neighboring pairs. Compare them with the paired ReCharge control to assess sensitivity to sample construction. The [result table](README.md) reports each model and the validation-selected mixtures.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

### Install dependencies

```bash
python -m pip install -c constraints-replay.txt -e ".[test,ncm]" python-calamine==0.5.4
```

### Check the extracted sources

```bash
python -c "from experiments.cs2_benchmark.physical import FILES, source_root; print([source_root('../artifacts/article_sources', m) for m in FILES])"
```

### Fit one model on prepared inputs

```bash
python -m experiments.cs2_benchmark.train liu --data runs/cs2_data --out runs/cs2_results
```

## Files and provenance

- [`train.py`](train.py)
- [`INPUTS.md`](INPUTS.md)
- [`physical.py`](physical.py)
- [`../xjtu_paper26/run.py`](../xjtu_paper26/run.py)
- [`../benchmark26/sequence.py`](../benchmark26/sequence.py)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/cs2_benchmark/SOURCES.md)
