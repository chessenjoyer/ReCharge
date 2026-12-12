# Exploring the SoH results

Start with [Compare_SoH](Compare_SoH.ipynb) to inspect the errors, model components and weights for a given group.

| Notebook | What it does | Required files |
|---|---|---|
| [Compare_SoH](Compare_SoH.ipynb) | Compares five studies and counts the groups in which both errors fell | Saved tables in this repository |
| [PIKAN_table_7_1](PIKAN_table_7_1.ipynb) | Checks the cell splits and reconstructs Liu's offline comparison | Embedded tables |
| [Author_refits](Author_refits.ipynb) | Inspects training runs for Liu, Wang, Zhao and Yohannes | Saved tables by default, upstream files for optional refits |
| [Peng_Ridge_boosting](Peng_Ridge_boosting.ipynb) | Fits three regressors, selects the correction weight on validation cells and checks four results on XJTU-2C | [Peng run directory](#peng) and training data |

## Run the notebooks

From the repository root, install the notebook dependencies and launch JupyterLab.

```bash
python -m pip install -e ".[notebook]"
python -m jupyterlab Notebooks
```

Choose the kernel for this environment and run the cells in order. The [training guide](../benchmarks/README.md) explains how to rerun the experiments.

## Peng

The Ridge experiment requires `peng_srl_soh` and `wang_pinn4soh_full/data` under `artifacts/article_sources/`. Point `RECHARGE_PENG_RUN` at a [completed run](../benchmarks/README.md) containing the `peng`, `tabm` and `peng_neural` stages. For the original ReCharge runs the loader can locate the named directories under `artifacts` automatically.

PowerShell example for a run under `artifacts/full_run`

```powershell
$env:RECHARGE_ARTIFACTS = (Resolve-Path ./artifacts).Path
$env:RECHARGE_PENG_RUN = (Resolve-Path ./artifacts/full_run).Path
python -m jupyterlab Notebooks/Peng_Ridge_boosting.ipynb
```

## Protocols

| Study | Data and split | Training | Results |
|---|---|---|---|
| Liu · PIKAN | [Cell and cycle mapping](../soh/liu/pikan_table71.py) | [Ensemble refit](../soh/release/refit_liu.py) | [11 groups](../processed_results/full_refit/liu.csv) |
| Wang · PINN4SOH | [Author loader](../benchmarks/train_author_soh.py) | [Validation checkpoint](../benchmarks/train_author_soh.py) | [Matched cycles](../processed_results/full_suite/online_authors.csv) |
| Peng · self-referenced features | [CSV files and splits](../soh/peng/data.py) | [Tuning](../benchmarks/peng_tuned.py) · [Blending](../benchmarks/peng_online_neural_blends.py) | [Online tables](../processed_results/online_neural_blends/README.md) |
| Zhao · PGKAN | [Splits](../benchmarks/pgkan_online.py) | [Network](../benchmarks/train_author_soh.py) · [Ensembles](../benchmarks/pgkan_neural_blends.py) | [Four groups](../processed_results/online_neural_blends/comparisons.csv) |
| Yohannes · IAW-PI-EKAN | [Chemistries](../soh/yohannes/all_chemistries.py) | [Network](../soh/yohannes/refit_chemistry_checkpoints.py) · [Ensembles](../benchmarks/yohannes_online_neural_blends.py) | [Before and after charge](../processed_results/yohannes_chemistries/README.md) |

[Original Russian guide](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/Notebooks/README.md)
