# ReCharge · Cross-cell battery health estimation

**When Does a Sequence Model Improve Cross-Cell Battery Health Estimation?**

Research code and data tables for the manuscript by Vladislav Kiselev.

[Reproduce the results](paper/README.md) · [Study design](REVIEW_CORE_ONLINE.md) · [XJTU](experiments/benchmark26/README.md) · [CALCE CS2](experiments/cs2_benchmark/README.md) · [Code guide](GUIDE.md)

At the end of a charge, can a model estimate the current state of health (SoH) of a cell it has never seen in training? We compare **B**, a blend of two CatBoost models, with **H**, a blend that also uses a neural network over recent charges. Both receive the same charge records. Validation cells determine the weights and checkpoints.

**The answer depends on the reference measurement.** On XJTU, adding the network reduced average RMSE by 10.8%. The gain came from the three regimes with retrospectively reconstructed labels. In the three regimes with directly measured capacity, the two CatBoost models alone gave lower point estimates for both errors. On CALCE CS2, the network slightly reduced RMSE and increased MAPE.

## Ten training seeds with fixed model choices

Each pair is **RMSE in SoH percentage points / MAPE in percent**. Lower is better. The last column gives the change in RMSE from B to H and its 95% paired cell bootstrap interval. Differences use unrounded scores.

| Test cohort | Cells | B · two CatBoost models | H · trees and sequence model | RMSE change [95% interval] |
|---|---:|---:|---:|---:|
| XJTU · six regimes | 13 | 0.1746 / 0.1237 | **0.1558 / 0.1113** | −0.0188 [−0.0245, −0.0146] |
| XJTU · measured | 7 | **0.1264 / 0.0842** | 0.1284 / 0.0900 | +0.0020 [−0.0023, +0.0060] |
| XJTU · reconstructed | 6 | 0.2229 / 0.1632 | **0.1832 / 0.1326** | −0.0397 [−0.0504, −0.0320] |
| CALCE CS2 · four outer folds | 4 | 0.5802 / **0.5236** | **0.5748** / 0.5347 | −0.0055 [−0.0158, −0.0010] |

![Paired changes in RMSE and MAPE. H improves both metrics only in the reconstructed XJTU subset and the pooled six-regime comparison.](paper/paired.png)

[Full estimates and intervals](paper/intervals.csv) · [XJTU cell scores](paper/seeds_xjtu/by_cell_10.csv) · [CS2 cell scores](paper/seeds_cs2/scores.csv) · [Five-seed ablation by regime](paper/ablation.csv)

## Verify the table on a CPU

Run from the root of this branch with Python 3.12. This calculation needs only NumPy, pandas and the included cell scores.

```bash
git clone --branch codex/english --single-branch https://github.com/chessenjoyer/ReCharge.git
cd ReCharge
python -m pip install -c constraints-replay.txt numpy pandas
python paper/intervals.py --check
```

The check compares 24 rows, including both five-seed subsets, all ten seeds and both error metrics. It takes no raw battery files. For retraining, follow the [XJTU](paper/seeds_xjtu/README.md) and [CALCE](paper/seeds_cs2/README.md) instructions.

## What the experiment measures

- **Inputs.** Current, voltage, timing and available history through this charge. XJTU includes temperature. We exclude cell identity, regime labels, future measurements and the held-out cell's discharge capacity. The target is reference capacity divided by nominal capacity.
- **XJTU.** We split 55 cells into 42 development cells and 13 test cells. Three folds on development cells determine model choices. B combines history and profile corrections at 72% and 28%. H uses 52% and 17% for the same corrections and 31% for an SE-CNN-LSTM at epoch 130.
- **CALCE CS2.** Each of four cells serves once as the outer test cell. Inner validation on the other three chooses the [fold-specific weights and network](paper/seeds_cs2/README.md). Models are trained locally on CS2.
- **Uncertainty.** Training seeds vary initialization. They do not add independent cells. Intervals resample whole cells within regimes, keeping both models and all seeds paired. They condition on the fitted predictions.
- **Scope.** We explored the XJTU test split in earlier work and added the two-model comparison retrospectively. Regime and label construction vary together. These data cannot isolate a causal effect of label reconstruction or establish a universal ranking.

The broader comparison used **five seeds** for all candidates. See the [15 XJTU methods](experiments/benchmark26/README.md), [23 CS2 methods](experiments/cs2_benchmark/README.md) and [reference-label audit](experiments/xjtu_evidence/README.md). Only B and H have ten-seed results.

## Earlier experiments

The following studies used different inputs or scoring rules. Their scores belong to their own protocols. [Comparison tables and sources](BENCHMARKS.md) · [Repository checks](REPOSITORY_REVIEW.md) · [Original Russian documentation](https://github.com/chessenjoyer/ReCharge/tree/0baa3b1e9081daaa4741626c47b16d2bb805ec96)

<details>
<summary>Separate and pooled ensembles on XJTU with known operating regimes</summary>

Each entry reports RMSE / MAPE.

<!-- xjtu-training:start -->

Across 13 test cells and 5,587 cycles, the tuned pooled ensemble reduced mean RMSE by **10.8%** and mean MAPE by **16.3%** relative to separate ensembles. Both errors fell in 5 of 6 regimes.

| Regime (test cells) | Validation, separate | Validation, pooled | Test, separate | Test, pooled | Test reduction, RMSE / MAPE |
|---|---:|---:|---:|---:|---:|
| 2C (2) | **0.3879 / 0.3060** | 0.8555 / 0.6573 | 1.0201 / 0.8823 | **0.7969 / 0.6179** | 21.9% / 30.0% |
| 3C (3) | **1.2326 / 0.9407** | 1.4623 / 1.1163 | 0.9856 / 0.8082 | **0.7391 / 0.6661** | 25.0% / 17.6% |
| R2.5 (2) | **0.8709 / 0.6008** | 1.7776 / 1.2292 | **0.7144 / 0.5641** | 0.7495 / 0.6187 | −4.9% / −9.7% |
| R3 (2) | 0.8994 / 0.7994 | **0.8589 / 0.6561** | 1.0408 / 0.9478 | **0.9931 / 0.8220** | 4.6% / 13.3% |
| RW (2) | **0.6854 / 0.5182** | 1.2742 / 0.9674 | 0.7003 / 0.6385 | **0.6902 / 0.5322** | 1.4% / 16.6% |
| satellite (2) | **1.2017 / 1.0263** | 1.7193 / 1.4373 | 0.8108 / 0.6841 | **0.7365 / 0.5289** | 9.2% / 22.7% |
| **Mean** | **0.8797 / 0.6986** | 1.3246 / 1.0106 | 0.8787 / 0.7542 | **0.7842 / 0.6310** | 10.8% / 16.3% |

<!-- xjtu-training:end -->

<!-- xjtu-capacity:start -->

**Pooled ensemble.** TabPFN 48%, MLP 18%, Wang PINN4SOH 14%, CatBoost 13%, RBF 7%. The search on 42 development cells covered 27 models and 61 alternative configurations. After fixing the weights, we evaluated 432 combinations of settings for the five components. Both selection steps used validation results only. [Selected settings](experiments/xjtu_capacity/results/selection.json) · [Scores by regime](experiments/xjtu_capacity/results/selected_by_group.csv) · [Test results before and after tuning](experiments/xjtu_capacity/README.md)

**Regime labels.** TabPFN, MLP, CatBoost and RBF account for 86% of the weight and use six one-hot regime indicators. The separate ensembles also need a regime label to choose the right model at prediction time. [Experiment without regime labels](experiments/xjtu_online/README.md).

<!-- xjtu-capacity:end -->

</details>

<details>
<summary>Loss terms, partial charging and transfer to new regimes</summary>

<!-- xjtu-studies:start -->

**Wang's PINN4SOH loss.** In three-fold cross-validation on 42 cells, the standalone network scored 5.1111 / 4.3254 with SoH labels alone, 3.1025 / 2.7521 with the dynamics residual and **3.0970 / 2.6978** with both penalties. Each cell carried equal weight. Both penalties reduced the network's RMSE at 30 and 60 epochs. In an ensemble with a 14% weight on PINN4SOH, RMSE fell at 30 epochs and rose slightly at 60. [Epoch controls and repeat runs on the 13 previously evaluated test cells](experiments/xjtu_wang_loss_ablation/README.md)

**Transfer to unseen regimes.** On the same 42 cells, CatBoost scored **1.3531 / 1.1173** with other training cells from the target regime and 1.6295 / 1.3891 when that regime was excluded from training. Each pair used the same evaluation cycles, training cell count and seed (0). Each regime contributes equally to the mean. RMSE rose most in RW and 2C and fell in R3. The 13 test cells were excluded from this experiment. [Splits and transfer results](experiments/xjtu_unseen_regime/README.md)

**SoH from early charging.** CatBoost uses features derived from current, voltage and elapsed time within each charge window. All windows cover the same 17,558 validation cycles from 42 cells and 5,585 test cycles from 13 cells. We computed errors per cell and then averaged across cells. Times are medians over test cycles.

| Charge observed | Median test time (min) | Validation RMSE / MAPE | Test RMSE / MAPE |
|---|---:|---:|---:|
| 0.10 Ah | 1.51 | 2.2001 / 1.7825 | 2.1549 / 1.7370 |
| 0.25 Ah | 3.76 | 1.5647 / 1.2355 | 1.4947 / 1.2253 |
| 0.50 Ah | 7.51 | 1.3677 / 1.0896 | 1.3109 / 1.0896 |
| Full charge stage | 49.57 | 1.1839 / 1.0303 | 0.9279 / 0.8001 |

<!-- xjtu-studies:end -->

</details>

<details>
<summary>Protocol comparisons with published studies</summary>

<!-- article-comparison:start -->

Scores are **RMSE (SoH percentage points) / MAPE (%)**. Lower is better. A dash means no verified score. Bold values mark the lowest comparable error for each metric at the published precision.

### Online

Each prediction uses only measurements available by that cycle. Scaling parameters come from training cells.

<details>
<summary>Online summary</summary>

| Protocol | Paper (test) | Ensemble (validation) | Ensemble (test) | Single model (validation) | Single model (test) | Ensemble members and weights |
|---|---:|---:|---:|---:|---:|---|
| **Peng · GBDT / TabPFN** | 0.8668 / — | **1.3719** / **0.8006** | **0.8341** / **0.7451** | 1.6274 / 1.0111 | 1.0269 / 0.9005 | [Groups (11)](#peng-online) |
| **Liu · PIKAN** | — | **1.4067** / **0.8260** | **0.8086** / **0.7309** | 1.6274 / 1.0111 | 0.9859 / 0.8756 | [Groups (11)](#liu-online) |
| **Wang · PINN4SOH** | — / 0.87 (reference only) | **1.4067** / **0.8260** | **0.8086** / **0.7309** | 1.6274 / 1.0111 | 0.9859 / 0.8756 | [Groups (11)](#wang-online) |
| **Zhao · PGKAN** | — | **1.4370** / **0.9239** | **0.9303** / **0.8036** | 1.6185 / 1.0486 | 1.0398 / 0.8985 | [Groups (4)](#zhao-online) |
| **Yohannes · PI-EKAN, before charging** | 0.5294 / 0.4657 (reference only) | **0.7853** / **0.6790** | **0.9101** / **0.6599** | 0.8016 / 0.7034 | 1.1755 / 0.7357 | [Groups (8)](#yohannes-online-before-charge) |
| **Yohannes · PI-EKAN, after charging** | 0.5294 / 0.4657 (reference only) | **0.7781** / **0.6665** | 0.8548 / 0.6109 | 0.7938 / 0.6905 | **0.7667** / **0.6081** | [Groups (8)](#yohannes-online-after-charge) |

</details>

**Validation cycles.** Peng · GBDT / TabPFN, Liu · PIKAN, Wang · PINN4SOH — 242 435. Zhao · PGKAN — 242 738. Yohannes · PI-EKAN, before charging — 15 713. Yohannes · PI-EKAN, after charging — 15 734.

**Groups where the ensemble lowers the published test error.** Peng — 7/11 · RMSE.


Peng evaluates 68 119 cycles. [Table 10](https://www.mdpi.com/1996-1073/19/20/4805#energies-19-04805-t010) reports RMSE only. ReCharge computes the mean of the eleven group minima.

### Offline

This retrospective protocol uses the complete test-cell record, including future cycles.

<details>
<summary>Offline summary</summary>

| Protocol | Paper (test) | Ensemble (validation) | Ensemble (test) | Single model (validation) | Single model (test) | Ensemble members and weights |
|---|---:|---:|---:|---:|---:|---|
| **Liu · PIKAN** | — | 0.6830 / **0.4554** | **0.4335** / **0.3911** | **0.6826** / 0.4914 | 0.5888 / 0.5292 | [Groups (11)](#liu-offline) |
| **Wang · PINN4SOH** | — / 0.87 (reference only) | 0.6830 / **0.4554** | **0.4335** / **0.3911** | **0.6826** / 0.4914 | 0.5888 / 0.5292 | [Groups (11)](#wang-offline) |
| **Yohannes · PI-EKAN** | **0.5294** / **0.4657** | **0.9264** / **0.6593** | 0.5407 / 0.4914 | 0.9858 / 0.8252 | 0.5862 / 0.5183 | [Groups (8)](#yohannes-offline) |

</details>

**Validation cycles.** Liu · PIKAN, Wang · PINN4SOH — 242 547. Yohannes · PI-EKAN — 15 416.

**Groups where the ensemble lowers the published test error.** Wang — 10/10 · both, Yohannes — 5/8 · both.


Test results influenced some offline configuration choices. For Wang, the authors' scorer averages segment errors and uses predictions in the MAPE denominator. Ten groups are comparable. MIT differs between [Table 2](https://www.nature.com/articles/s41467-024-48779-z/tables/2) and Table S6. Yohannes reports the mean error of ten runs in [Table S4](https://ars.els-cdn.com/content/image/1-s2.0-S2666546826002545-mmc1.docx).

## How the papers selected models

ReCharge calculated the local validation errors. The Peng paper column shows the configuration with the lowest published test RMSE in each group.

<details>
<summary>Selection criteria across five studies</summary>

| Study and datasets | Model or epoch selection | Interpretation of test scores |
|---|---|---|
| **Peng · GBDT, Ridge and TabPFN**<br>XJTU (2C, 3C, R2.5, R3, RW, satellite), TJU (1–3), MIT, HUST. | The study fixed eight model and feature combinations and trained them on development cells. Pipeline B also fitted scaling on those cells. Table 10 does not select a winner on a separate validation set. | For each configuration, the authors averaged per-cell test RMSE and took the median of five runs. Table 10 highlights the lowest of eight test scores per group, e.g. history-based GBDT at 0.830 pp on XJTU-2C and raw-feature TabPFN at 0.780 pp on XJTU-3C. ReCharge selects weights on validation data. [Table 10](https://www.mdpi.com/1996-1073/19/20/4805#energies-19-04805-t010) · [Training and test](https://github.com/13927/srl-battery-soh/blob/27306249f439c68c06bdd0f6a8f9fb23cda8aa7b/experiments/bexp50_linear_baseline.py#L126-L155) · [GBDT and Ridge](https://github.com/13927/srl-battery-soh/blob/27306249f439c68c06bdd0f6a8f9fb23cda8aa7b/experiments/bexp56_strict_rerun.py#L59-L64) · [TabPFN](https://github.com/13927/srl-battery-soh/blob/27306249f439c68c06bdd0f6a8f9fb23cda8aa7b/experiments/bexp60_strict_tabpfn_cpu.py#L13-L24) |
| **Liu · PIKAN**<br>XJTU B1–B6, TJU B1–B3, MIT, HUST. | PIKAN_opt checkpoints when validation MSE improves. In all four dataset scripts, the outer search tests each pair of loss weights α and β and retains the pair with the lowest test MAPE. | The published XJTU loop runs only B6 (satellite), which leaves the other batches undocumented in that version. Repository Table 7.1 reports individual variants. Dashes indicate unverified journal scores. [PIKAN_opt](https://github.com/USTC-AI4EEE/PIKAN/blob/c8087c41e2a31831f9f6518fb03858c38e711bee/Model/PIKAN_opt.py#L224-L249) · [XJTU](https://github.com/USTC-AI4EEE/PIKAN/blob/c8087c41e2a31831f9f6518fb03858c38e711bee/main_our_models_optimize_XJTU.py#L104-L154) · [TJU](https://github.com/USTC-AI4EEE/PIKAN/blob/c8087c41e2a31831f9f6518fb03858c38e711bee/main_our_models_optimize_TJU.py#L198-L209) · [MIT](https://github.com/USTC-AI4EEE/PIKAN/blob/c8087c41e2a31831f9f6518fb03858c38e711bee/main_our_models_optimize_MIT.py#L121-L134) · [HUST](https://github.com/USTC-AI4EEE/PIKAN/blob/c8087c41e2a31831f9f6518fb03858c38e711bee/main_our_models_optimize_HUST.py#L122-L135) · [Repository Table 7.1](https://github.com/USTC-AI4EEE/PIKAN/blob/c8087c41e2a31831f9f6518fb03858c38e711bee/README.md#71-results-of-regular-experiments-on-four-datasets) |
| **Wang · PINN4SOH**<br>XJTU B1–B6, TJU B1–B3, MIT, HUST. | Supplementary Note 3 describes a search over depth, width, α and β without specifying the selection split. The article reports a roughly 6:2:2 cell split. The code holds out whole test cells and randomly splits adjacent-cycle pairs from development cells 80/20. | A lower validation MSE triggers checkpointing and test evaluation. Archived predictions reproduce Table 2 for ten offline groups. MIT differs from Supplementary Table S6. Online comparisons use the published scores for context. [Methods](https://www.nature.com/articles/s41467-024-48779-z) · [Architecture search, Note 3](https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-024-48779-z/MediaObjects/41467_2024_48779_MOESM1_ESM.pdf#page=14) · [XJTU split](https://github.com/wang-fujin/PINN4SOH/blob/cc3cc5053caf38f04e0665f7f88cb109144d035e/main_XJTU.py#L11-L27) · [Loader](https://github.com/wang-fujin/PINN4SOH/blob/cc3cc5053caf38f04e0665f7f88cb109144d035e/dataloader/dataloader.py#L149-L174) · [Epoch selection](https://github.com/wang-fujin/PINN4SOH/blob/cc3cc5053caf38f04e0665f7f88cb109144d035e/Model/Model.py#L277-L314) · [Table 2](https://www.nature.com/articles/s41467-024-48779-z/tables/2) |
| **Zhao · PGKAN**<br>XJTU and TJU with batches pooled within each dataset, MIT, HUST. | The supplement reports validation-based tuning and stopping. The code holds out test cells, splits development pairs randomly 80/20 and sets hyperparameters per dataset. It logs test scores when validation MSE improves. | We could not verify absolute RMSE and MAPE pairs for these four groups. On TJU, the supplement lists 105 development and 25 test cells. The code and our refit use 104 and 26. The difference is in batch 3. Counts agree elsewhere. [Supplementary Table I](https://ars.els-cdn.com/content/image/1-s2.0-S2352152X26044324-mmc1.pdf) · [TJU split](https://github.com/USTC-AI4EEE/PGKAN/blob/ab77ef14edc4b0c4cafa65771b834950a4292fb4/train_pgkan_pde.py#L291-L315) · [Epoch selection](https://github.com/USTC-AI4EEE/PGKAN/blob/ab77ef14edc4b0c4cafa65771b834950a4292fb4/Model/PGKAN.py#L679-L701) |
| **Yohannes · IAW-PI-EKAN**<br>XJTU/NCM, TJU/NCA, TJU/NCM_NCA, CALCE/LCO, SNL/LFP, HNEI (NCM_LCO in code), Stanford/NCA, NA-ion. | The main experiment fixes the PI-EKAN architecture and assigns distinct cells to training, validation and testing. A relative improvement in validation MSE above 0.1% triggers checkpointing and test evaluation. The optional random search covers baseline models. | Table S4 averages ten test errors per dataset using current-charge features. XJTU gives 0.7148 pp RMSE and 0.5942% MAPE. Both online variants use different preprocessing, so S4 serves as a reference. [Network configuration](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH/blob/40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa/main_pi_ekan.py#L5-L43) · [Epoch selection and test](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH/blob/40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa/util/training.py#L257-L328) · [Baseline search](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH/blob/40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa/main_baseline.py#L17-L39) · [Tables S1 and S4](https://ars.els-cdn.com/content/image/1-s2.0-S2666546826002545-mmc1.docx) |

</details>

## Results and ensembles by dataset

<a id="peng-online"></a>

### Bo Peng · Deployable Self-Referenced Features · online

Peng highlights the lowest test RMSE among eight configurations per group. ReCharge selected from 39–42 single models per group by the lowest RMSE across pooled validation cycles, breaking ties by MAPE. Test errors are equal-weight cell averages followed by the median across five runs. [Candidates](processed_results/selections/article_singles.csv) · [Selection rules](#how-the-papers-selected-models)

<details>
<summary>Scores and ensemble weights by group (11)</summary>

Each group uses the lowest reported test RMSE in Table 10, multiplied by 100 to give SoH percentage points. ReCharge calculates the mean across groups. The paper omits validation scores and MAPE here. [Table 10](https://www.mdpi.com/1996-1073/19/20/4805#energies-19-04805-t010)

| Group | Paper (test) | Ensemble (validation) | Ensemble (test) | Single model (validation) | Single model (test) | Ensemble members and weights |
|---|---:|---:|---:|---:|---:|---|
| **XJTU-2C** | **0.830** / —<br>GBDT history | **0.3879** / **0.3060** | 1.0201 / **0.8823** | 0.4759 / 0.3548 | 1.0847 / 0.9279<br>`tabpfn_history` | `tabpfn_history` 49.34%<br>`tabpfn_raw` 21.45%<br>`pi_rbf_trend` 15.27%<br>`catboost_d6` 11.66%<br>`histgb_l31` 2.28%<br>Wear and recovery filter |
| **XJTU-3C** | **0.780** / —<br>TabPFN raw | **1.2326** / **0.9407** | 0.9856 / **0.8082** | 1.3726 / 1.0897 | 1.6086 / 1.3926<br>`cnn_cbam_transformer` | `tabpfn_history` 41%<br>`cnn_cbam_transformer` 30%<br>`tabpfn_raw` 14%<br>`histgb_l7` 10%<br>`rbf_trend` 5% |
| **XJTU-R2.5** | 0.841 / —<br>GBDT raw | **0.8709** / **0.6008** | 0.7144 / **0.5641** | 0.9507 / 0.7453 | **0.7048** / 0.5951<br>`cnn_transformer` | `cnn_cbam_transformer` 29%<br>`cnn_transformer` 22%<br>`tabpfn_history` 21%<br>`transformer` 16%<br>`spline_trend` 12%<br>tabpfn_history, weight up to 50% (high SoH) |
| **XJTU-R3** | 1.177 / —<br>GBDT srl | **0.8994** / 0.7994 | **1.0408** / **0.9478** | 1.0161 / **0.7830** | 1.3823 / 1.1732<br>`tabpfn_history` | `tabpfn_history` 41.28%<br>`tabm_history` 28.26%<br>`rbf_raw` 18.96%<br>`tabpfn_raw` 11.51%<br>Holt (3)<br>local trend, block 4, weight 100% adjusted for model disagreement |
| **XJTU-RW** | **0.607** / —<br>TabPFN raw | **0.6854** / **0.5182** | 0.7003 / 0.6385 | 0.8913 / 0.6889 | 0.7589 / **0.6377**<br>`rbf_raw` | `tabm_raw` 32.63%<br>`ridge_0.1` 25.6%<br>`tabpfn_history` 21.44%<br>`rbf_raw` 20.33%<br>EMA with lag correction (4)<br>component median, weight up to 75% (all cycles) |
| **XJTU-satellite** | 0.926 / —<br>TabPFN history | **1.2017** / **1.0263** | **0.8108** / **0.6841** | 1.3776 / 1.1650 | 0.9381 / 0.7795<br>`additive_charge_gp` | `additive_charge_gp` 73%<br>`cnn_cbam_transformer` 27%<br>Holt (8)<br>local trend, block 32, weight 50% each cycle |
| **TJU-1** | **0.655** / —<br>TabPFN raw | **0.7026** / **0.6607** | 0.6651 / **0.6556** | 0.7949 / 0.7166 | 0.9497 / 0.8722<br>`cnn_transformer` | `tabpfn_raw` 33.25%<br>`histgb_l31` 24.21%<br>`spline_trend` 15.42%<br>`catboost_d6` 14.88%<br>`tabpfn_history` 12.24%<br>tabpfn_raw, weight up to 75% (high SoH) |
| **TJU-2** | 0.363 / —<br>TabPFN srl | **0.4466** / **0.4075** | **0.3232** / **0.3421** | 0.5323 / 0.4550 | 0.4809 / 0.4659<br>`spline_trend` | `pi_rbf_trend` 35.77%<br>`histgb_l7` 30.14%<br>`tabpfn_history` 19.17%<br>`tabm_history` 14.93%<br>Holt (3)<br>tabpfn_history, weight up to 25% (high SoH) |
| **TJU-3** | 1.119 / —<br>GBDT raw | **0.4665** / **0.4911** | **1.1173** / **1.3099** | 0.4902 / 0.5076 | 1.1535 / 1.3405<br>`gru` | `gru` 31.73%<br>`tabpfn_history` 26.55%<br>`tabpfn_raw` 15.97%<br>`kan` 13.62%<br>`transformer` 12.13%<br>EMA with lag correction (12)<br>component median, weight up to 50% (all cycles) |
| **HUST** | 2.059 / —<br>GBDT history | **1.9666** / **1.3550** | **1.6260** / **1.2523** | 2.3402 / 1.7768 | 2.0300 / 1.6013<br>`kan` | `tabm_history` 53.49%<br>`tabpfn_raw` 16.25%<br>`spline_trend` 15.54%<br>`tabpfn_history` 14.73%<br>Holt (8)<br>Wear and recovery filter<br>component median, weight up to 25% (all cycles) |
| **MIT** | 0.178 / —<br>TabPFN history | **0.2430** / **0.1397** | **0.1710** / **0.1107** | 0.2848 / 0.1573 | 0.2042 / 0.1196<br>`tabpfn_raw` | `tabpfn_raw` 64%<br>`tabpfn_history` 25%<br>`cnn_cbam_transformer` 7%<br>`gru` 2%<br>`spline_trend` 2%<br>EMA with lag correction (4, on declines only)<br>local trend, block 12, weight 100% adjusted for model disagreement |
| **Overall** | 0.8668 / — | **1.3719** / **0.8006** | **0.8341** / **0.7451** | 1.6274 / 1.0111 | 1.0269 / 0.9005 | — |

</details>

Three validation splits by cell determine the weights of up to five models. The Peng experiments also test conditional weights and a causal filter. Each recipe lists base weights followed by any correction. [Base weights](processed_results/peng_cnn_blend/plans.json) · [Selection](processed_results/peng_online_selection/README.md) · [Final parameters](processed_results/peng_online_selection/plans.json)

### When can the model estimate SoH?

The Peng, Liu, Wang and Zhao protocols use the current charge. Before charging, the Yohannes variant uses seven features from the last completed charge and the history up to that point. After charging, it uses the current record and can also score the first cycle. [Features and splits](processed_results/yohannes_chemistries/README.md)

### Other studies

The Liu and Wang online comparisons use the same 66 751 test cycles. [Protocol alignment](BENCHMARKS.md#protocol-alignment) · [Published scores](processed_results/selections/published_article_metrics.csv)

<a id="liu-online"></a>

#### Online · Liu · PIKAN

<details>
<summary>Scores and ensemble weights by group (11)</summary>

We could not verify absolute RMSE and MAPE for these groups in the journal article. The archival analysis covers Table 7.1 of the authors' repository. [Article](https://doi.org/10.1016/j.est.2026.120860)

| Group | Paper (test) | Ensemble (validation) | Ensemble (test) | Single model (validation) | Single model (test) | Ensemble members and weights |
|---|---:|---:|---:|---:|---:|---|
| **XJTU_B1** | —<br>PIKAN | **0.3920** / **0.3082** | **1.0220** / **0.8836** | 0.4759 / 0.3548 | 1.0677 / 0.9075<br>`tabpfn_history` | `tabpfn_history` 49.34%<br>`tabpfn_raw` 21.45%<br>`pi_rbf_trend` 15.27%<br>`catboost_d6` 11.66%<br>`histgb_l31` 2.28% |
| **XJTU_B2** | —<br>PIKAN | **1.3462** / **1.0304** | **0.6746** / **0.5827** | 1.3726 / 1.0897 | 1.4674 / 1.2887<br>`cnn_cbam_transformer` | `tabpfn_history` 39.88%<br>`wang_60x3_data` 21.61%<br>`histgb_l7` 20.39%<br>`tabpfn_raw` 13.84%<br>`rbf_trend` 4.28% |
| **XJTU_B3** | —<br>PIKAN | **0.9390** / **0.7033** | 0.7916 / 0.6455 | 0.9507 / 0.7453 | **0.7003** / **0.5850**<br>`cnn_transformer` | `Transformer (width 140)` 46.15%<br>`tabm_history` 24.55%<br>`spline_trend` 15.63%<br>`tabpfn_history` 13.67% |
| **XJTU_B4** | —<br>PIKAN | **0.9216** / 0.8051 | **1.0363** / **0.9454** | 1.0161 / **0.7830** | 1.3429 / 1.1459<br>`tabpfn_history` | `tabpfn_history` 41.28%<br>`tabm_history` 28.26%<br>`rbf_raw` 18.96%<br>`tabpfn_raw` 11.51% |
| **XJTU_B5** | —<br>PIKAN | **0.7197** / **0.5570** | **0.6870** / 0.6449 | 0.8913 / 0.6889 | 0.6871 / **0.5843**<br>`rbf_raw` | `tabm_raw` 32.63%<br>`ridge_0.1` 25.6%<br>`tabpfn_history` 21.44%<br>`rbf_raw` 20.33% |
| **XJTU_B6** | —<br>PIKAN | 1.7059 / 1.3863 | **0.7776** / **0.6416** | **1.3776** / **1.1650** | 0.8625 / 0.7645<br>`additive_charge_gp` | `tabpfn_raw` 28.87%<br>`tabm_raw` 26.89%<br>`histgb_l7` 24.76%<br>`LSTM (width 132)` 19.48% |
| **TJU_B1** | —<br>PIKAN | **0.7053** / **0.6647** | **0.6631** / **0.6705** | 0.7949 / 0.7166 | 0.8940 / 0.8308<br>`cnn_transformer` | `tabpfn_raw` 33.25%<br>`histgb_l31` 24.21%<br>`spline_trend` 15.42%<br>`catboost_d6` 14.88%<br>`tabpfn_history` 12.24% |
| **TJU_B2** | —<br>PIKAN | **0.4535** / **0.4124** | **0.3293** / **0.3487** | 0.5323 / 0.4550 | 0.4812 / 0.4687<br>`spline_trend` | `pi_rbf_trend` 35.77%<br>`histgb_l7` 30.14%<br>`tabpfn_history` 19.17%<br>`tabm_history` 14.93% |
| **TJU_B3** | —<br>PIKAN | **0.4718** / **0.4990** | **1.1066** / **1.3061** | 0.4902 / 0.5076 | 1.1610 / 1.3564<br>`gru` | `GRU (width 73)` 31.73%<br>`tabpfn_history` 26.55%<br>`tabpfn_raw` 15.97%<br>`KAN (width 11)` 13.62%<br>`Transformer (width 96)` 12.13% |
| **HUST** | —<br>PIKAN | **2.0001** / **1.3849** | **1.6472** / **1.2640** | 2.3402 / 1.7768 | 2.0112 / 1.5905<br>`kan` | `tabm_history` 53.49%<br>`tabpfn_raw` 16.25%<br>`spline_trend` 15.54%<br>`tabpfn_history` 14.73% |
| **MIT** | —<br>PIKAN | **0.2579** / **0.1446** | **0.1591** / **0.1066** | 0.2848 / 0.1573 | 0.1698 / 0.1097<br>`tabpfn_raw` | `tabpfn_raw` 58.87%<br>`tabpfn_history` 32.65%<br>`spline_trend` 6.17%<br>`GRU (width 106)` 2.26%<br>`histgb_trend` 0.05% |
| **Overall** | — | **1.4067** / **0.8260** | **0.8086** / **0.7309** | 1.6274 / 1.0111 | 0.9859 / 0.8756 | — |

</details>

<a id="wang-online"></a>

#### Online · Wang · PINN4SOH

<details>
<summary>Scores and ensemble weights by group (11)</summary>

The paper reports offline scores. This online comparison uses matched cycles and standard MAPE. [Table 2](https://www.nature.com/articles/s41467-024-48779-z/tables/2) The abstract reports 0.87% MAPE across test cells and no overall RMSE. The ReCharge summary gives each of eleven groups equal weight. [Abstract](https://doi.org/10.1038/s41467-024-48779-z)

| Group | Paper (test) | Ensemble (validation) | Ensemble (test) | Single model (validation) | Single model (test) | Ensemble members and weights |
|---|---:|---:|---:|---:|---:|---|
| **XJTU_B1** | 0.94 / 0.70 (reference only)<br>PINN4SOH | **0.3920** / **0.3082** | **1.0220** / **0.8836** | 0.4759 / 0.3548 | 1.0677 / 0.9075<br>`tabpfn_history` | `tabpfn_history` 49.34%<br>`tabpfn_raw` 21.45%<br>`pi_rbf_trend` 15.27%<br>`catboost_d6` 11.66%<br>`histgb_l31` 2.28% |
| **XJTU_B2** | 1.22 / 1.13 (reference only)<br>PINN4SOH | **1.3462** / **1.0304** | **0.6746** / **0.5827** | 1.3726 / 1.0897 | 1.4674 / 1.2887<br>`cnn_cbam_transformer` | `tabpfn_history` 39.88%<br>`wang_60x3_data` 21.61%<br>`histgb_l7` 20.39%<br>`tabpfn_raw` 13.84%<br>`rbf_trend` 4.28% |
| **XJTU_B3** | 1.00 / 0.86 (reference only)<br>PINN4SOH | **0.9390** / **0.7033** | 0.7916 / 0.6455 | 0.9507 / 0.7453 | **0.7003** / **0.5850**<br>`cnn_transformer` | `Transformer (width 140)` 46.15%<br>`tabm_history` 24.55%<br>`spline_trend` 15.63%<br>`tabpfn_history` 13.67% |
| **XJTU_B4** | 1.05 / 0.71 (reference only)<br>PINN4SOH | **0.9216** / 0.8051 | **1.0363** / **0.9454** | 1.0161 / **0.7830** | 1.3429 / 1.1459<br>`tabpfn_history` | `tabpfn_history` 41.28%<br>`tabm_history` 28.26%<br>`rbf_raw` 18.96%<br>`tabpfn_raw` 11.51% |
| **XJTU_B5** | 1.35 / 1.05 (reference only)<br>PINN4SOH | **0.7197** / **0.5570** | **0.6870** / 0.6449 | 0.8913 / 0.6889 | 0.6871 / **0.5843**<br>`rbf_raw` | `tabm_raw` 32.63%<br>`ridge_0.1` 25.6%<br>`tabpfn_history` 21.44%<br>`rbf_raw` 20.33% |
| **XJTU_B6** | 0.97 / 0.63 (reference only)<br>PINN4SOH | 1.7059 / 1.3863 | **0.7776** / **0.6416** | **1.3776** / **1.1650** | 0.8625 / 0.7645<br>`additive_charge_gp` | `tabpfn_raw` 28.87%<br>`tabm_raw` 26.89%<br>`histgb_l7` 24.76%<br>`LSTM (width 132)` 19.48% |
| **TJU_B1** | 1.58 / 1.64 (reference only)<br>PINN4SOH | **0.7053** / **0.6647** | **0.6631** / **0.6705** | 0.7949 / 0.7166 | 0.8940 / 0.8308<br>`cnn_transformer` | `tabpfn_raw` 33.25%<br>`histgb_l31` 24.21%<br>`spline_trend` 15.42%<br>`catboost_d6` 14.88%<br>`tabpfn_history` 12.24% |
| **TJU_B2** | 1.32 / 1.19 (reference only)<br>PINN4SOH | **0.4535** / **0.4124** | **0.3293** / **0.3487** | 0.5323 / 0.4550 | 0.4812 / 0.4687<br>`spline_trend` | `pi_rbf_trend` 35.77%<br>`histgb_l7` 30.14%<br>`tabpfn_history` 19.17%<br>`tabm_history` 14.93% |
| **TJU_B3** | 0.79 / 0.80 (reference only)<br>PINN4SOH | **0.4718** / **0.4990** | **1.1066** / **1.3061** | 0.4902 / 0.5076 | 1.1610 / 1.3564<br>`gru` | `GRU (width 73)` 31.73%<br>`tabpfn_history` 26.55%<br>`tabpfn_raw` 15.97%<br>`KAN (width 11)` 13.62%<br>`Transformer (width 96)` 12.13% |
| **HUST** | 0.87 / 0.78 (reference only)<br>PINN4SOH | **2.0001** / **1.3849** | **1.6472** / **1.2640** | 2.3402 / 1.7768 | 2.0112 / 1.5905<br>`kan` | `tabm_history` 53.49%<br>`tabpfn_raw` 16.25%<br>`spline_trend` 15.54%<br>`tabpfn_history` 14.73% |
| **MIT** | 0.74 / 0.65 (reference only)<br>PINN4SOH | **0.2579** / **0.1446** | **0.1591** / **0.1066** | 0.2848 / 0.1573 | 0.1698 / 0.1097<br>`tabpfn_raw` | `tabpfn_raw` 58.87%<br>`tabpfn_history` 32.65%<br>`spline_trend` 6.17%<br>`GRU (width 106)` 2.26%<br>`histgb_trend` 0.05% |
| **Overall** | — / 0.87 (reference only) | **1.4067** / **0.8260** | **0.8086** / **0.7309** | 1.6274 / 1.0111 | 0.9859 / 0.8756 | — |

</details>

<a id="zhao-online"></a>

#### Online · Zhao · PGKAN

Ridge fits an age trend and HistGB predicts its residual from charge features. Validation gave this combined prediction 20% weight on XJTU and TJU, and zero on MIT and HUST. [Ablation](processed_results/pgkan_age_residual/README.md)

<details>
<summary>Scores and ensemble weights by group (4)</summary>

Figures 5 and S1 do not give exact absolute scores for these four groups. The abstract reports a relative MAPE reduction. [Figure 5](https://ars.els-cdn.com/content/image/1-s2.0-S2352152X26044324-gr5_lrg.jpg)

| Group | Paper (test) | Ensemble (validation) | Ensemble (test) | Single model (validation) | Single model (test) | Ensemble members and weights |
|---|---:|---:|---:|---:|---:|---|
| **XJTU** | —<br>PGKAN | **1.5612** / **1.2304** | **1.0035** / **0.8735** | 1.6585 / 1.2848 | 1.0560 / 0.9293<br>`histgb` | `histgb` 43.68%<br>`PI-KAN (width 8)` 29.12%<br>`spline Ridge + HistGB on residuals` 20%<br>`KAN (width 21)` 7.2% |
| **TJU** | —<br>PGKAN | **0.7725** / **0.7069** | **0.8265** / **0.8737** | 0.8002 / 0.7408 | 0.8629 / 0.8895<br>`histgb` | `histgb` 68.99%<br>`spline Ridge + HistGB on residuals` 20%<br>`ridge` 9.41%<br>`kan_24x2_data` 1.6% |
| **MIT** | —<br>PGKAN | 0.4127 / **0.2288** | 0.2573 / 0.2154 | **0.4087** / 0.2514 | **0.2504** / **0.1978**<br>`histgb` | `histgb` 58.56%<br>`LSTM (width 91)` 37.44%<br>`KAN (width 11)` 4% |
| **HUST** | —<br>PGKAN | **1.9625** / **1.4170** | **1.6340** / **1.2518** | 2.2409 / 1.6576 | 1.9899 / 1.5775<br>`kan (width 21)` | `histgb` 45.57%<br>`LSTM (width 91)` 38.82%<br>`ridge` 12.61%<br>`KAN (width 21)` 3% |
| **Overall** | — | **1.4370** / **0.9239** | **0.9303** / **0.8036** | 1.6185 / 1.0486 | 1.0398 / 0.8985 | — |

</details>

<a id="yohannes-online-before-charge"></a>

#### Online · Yohannes · PI-EKAN, before charging

<details>
<summary>Scores and ensemble weights by group (8)</summary>

Table S4 uses the current charge. Estimates before charging use the preceding record and omit the first cycle. [Supplementary Table S4](https://ars.els-cdn.com/content/image/1-s2.0-S2666546826002545-mmc1.docx) Table S4 reports the mean across eight datasets. [Supplementary Table S4](https://ars.els-cdn.com/content/image/1-s2.0-S2666546826002545-mmc1.docx)

| Group | Paper (test) | Ensemble (validation) | Ensemble (test) | Single model (validation) | Single model (test) | Ensemble members and weights |
|---|---:|---:|---:|---:|---:|---|
| **XJTU (NCM)** | 0.7148 / 0.5942 (reference only)<br>PI-EKAN | **0.7704** / 0.6220 | **1.6030** / **1.3479** | 0.7755 / **0.6207** | 1.6543 / 1.3882<br>`spline` | `spline` 96%<br>`ridge` 4% |
| **TJU (NCA)** | 0.3365 / 0.2798 (reference only)<br>PI-EKAN | **0.1789** / **0.1618** | **1.9640** / **0.3653** | 0.2346 / 0.1893 | 3.6864 / 0.5569<br>`rbf` | `GRU (width 226)` 30.41%<br>`rbf` 28.07%<br>`spline` 18.47%<br>`MLP` 18.05%<br>`ridge` 5% |
| **TJU (NCM_NCA)** | 0.3868 / 0.3890 (reference only)<br>PI-EKAN | **0.4187** / **0.2555** | 0.3967 / 0.3881 | 0.4395 / 0.3719 | **0.3133** / **0.3245**<br>`rbf` | `spline` 44.47%<br>`Transformer (width 68)` 24.36%<br>`IAW-PI-EKAN` 18.17%<br>`rbf` 13% |
| **CALCE (LCO)** | 0.5969 / 0.5317 (reference only)<br>PI-EKAN | **0.7528** / **0.6055** | 0.6471 / 0.5751 | 0.8242 / 0.7267 | **0.5803** / **0.5263**<br>`gru (width 457)` | `MLP` 40.7%<br>`CatBoost` 36.1%<br>`ridge` 19.2%<br>`PI-KAN (width 29)` 4% |
| **HNEI (NCM_LCO)** | 0.5357 / 0.4504 (reference only)<br>PI-EKAN | **0.3776** / **0.3662** | **0.7397** / **0.8126** | 0.4242 / 0.4048 | 1.1084 / 1.2008<br>`rbf` | `rbf` 56.42%<br>`CatBoost` 26.55%<br>`MLP` 8.21%<br>`ridge` 5.82%<br>`Transformer (width 68)` 3% |
| **SNL (LFP)** | 0.7429 / 0.6707 (reference only)<br>PI-EKAN | 0.9870 / 0.9966 | 1.2003 / 1.1795 | 0.9870 / 0.9966 | 1.2003 / 1.1795<br>`spline` | `spline` 100% |
| **NA-ion** | 0.1763 / 0.1614 (reference only)<br>PI-EKAN | 0.3423 / **0.2473** | 0.1545 / 0.1452 | **0.3407** / 0.2641 | **0.1540** / **0.1431**<br>`MLP` | `PI-MLP` 88.5%<br>`Transformer (width 48)` 4.75%<br>`MLP` 3%<br>`spline` 1.94%<br>`IAW-PI-EKAN` 1.81% |
| **Stanford (NCA)** | 0.7457 / 0.6486 (reference only)<br>PI-EKAN | **0.6364** / **0.5080** | **0.5757** / **0.4654** | 0.7010 / 0.5472 | 0.7072 / 0.5662<br>`rbf` | `rbf` 73%<br>`LSTM (width 278)` 27% |
| **Overall** | 0.5294 / 0.4657 (reference only) | **0.7853** / **0.6790** | **0.9101** / **0.6599** | 0.8016 / 0.7034 | 1.1755 / 0.7357 | — |

</details>

<a id="yohannes-online-after-charge"></a>

#### Online · Yohannes · PI-EKAN, after charging

<details>
<summary>Scores and ensemble weights by group (8)</summary>

Online normalization and feature selection differ from the original protocol in Table S4. [Supplementary Table S4](https://ars.els-cdn.com/content/image/1-s2.0-S2666546826002545-mmc1.docx) Table S4 reports the mean across eight datasets. [Supplementary Table S4](https://ars.els-cdn.com/content/image/1-s2.0-S2666546826002545-mmc1.docx)

| Group | Paper (test) | Ensemble (validation) | Ensemble (test) | Single model (validation) | Single model (test) | Ensemble members and weights |
|---|---:|---:|---:|---:|---:|---|
| **XJTU (NCM)** | 0.7148 / 0.5942 (reference only)<br>PI-EKAN | **0.6904** / **0.5568** | **1.4745** / **1.2650** | 0.6945 / 0.5569 | 1.5112 / 1.2952<br>`spline` | `spline` 97%<br>`ridge` 3% |
| **TJU (NCA)** | 0.3365 / 0.2798 (reference only)<br>PI-EKAN | **0.1602** / **0.1469** | 1.9081 / 0.3594 | 0.2123 / 0.1819 | **1.3180** / **0.3376**<br>`MLP` | `GRU (width 226)` 32.18%<br>`rbf` 29.7%<br>`spline` 18.48%<br>`MLP` 17.64%<br>`Transformer (width 48)` 2% |
| **TJU (NCM_NCA)** | 0.3868 / 0.3890 (reference only)<br>PI-EKAN | **0.4192** / **0.2523** | 0.3669 / 0.3594 | 0.4709 / 0.3213 | **0.1872** / **0.1850**<br>`spline` | `spline` 54.91%<br>`IAW-PI-EKAN` 21.35%<br>`Transformer (width 68)` 16.74%<br>`PI-KAN (width 257)` 7% |
| **CALCE (LCO)** | 0.5969 / 0.5317 (reference only)<br>PI-EKAN | **0.6635** / **0.4923** | 0.5425 / 0.4485 | 0.7386 / 0.6297 | **0.4078** / **0.3534**<br>`CatBoost` | `MLP` 39.96%<br>`CatBoost` 34.04%<br>`ridge` 26% |
| **HNEI (NCM_LCO)** | 0.5357 / 0.4504 (reference only)<br>PI-EKAN | **0.3435** / **0.3432** | **0.6130** / **0.6678** | 0.3962 / 0.3885 | 0.8714 / 0.9687<br>`rbf` | `rbf` 54.7%<br>`CatBoost` 28.18%<br>`PI-MLP` 8.2%<br>`ridge` 7.92%<br>`MLP` 1% |
| **SNL (LFP)** | 0.7429 / 0.6707 (reference only)<br>PI-EKAN | 1.0007 / 1.0072 | 1.2012 / 1.1813 | 1.0007 / 1.0072 | 1.2012 / 1.1813<br>`spline` | `spline` 100% |
| **NA-ion** | 0.1763 / 0.1614 (reference only)<br>PI-EKAN | **0.3373** / **0.2341** | 0.1571 / 0.1429 | 0.3403 / 0.2648 | **0.1379** / **0.1248**<br>`PI-MLP` | `MLP` 85.26%<br>`spline` 13%<br>`IAW-PI-EKAN` 1.74% |
| **Stanford (NCA)** | 0.7457 / 0.6486 (reference only)<br>PI-EKAN | **0.6429** / **0.5178** | 0.5749 / 0.4631 | 0.6994 / 0.5519 | **0.4991** / **0.4191**<br>`PI-MLP` | `rbf` 73.72%<br>`LSTM (width 278)` 23.28%<br>`ridge` 3% |
| **Overall** | 0.5294 / 0.4657 (reference only) | **0.7781** / **0.6665** | 0.8548 / 0.6109 | 0.7938 / 0.6905 | **0.7667** / **0.6081** | — |

</details>

<a id="liu-offline"></a>

#### Offline · Liu · PIKAN

<details>
<summary>Scores and ensemble weights by group (11)</summary>

We could not verify absolute RMSE and MAPE for these groups in the journal article. The archival analysis covers Table 7.1 of the authors' repository. [Article](https://doi.org/10.1016/j.est.2026.120860)

| Group | Paper (test) | Ensemble (validation) | Ensemble (test) | Single model (validation) | Single model (test) | Ensemble members and weights |
|---|---:|---:|---:|---:|---:|---|
| **XJTU_B1** | —<br>PIKAN | 0.5250 / 0.3753 | **0.3312** / **0.2950** | **0.4320** / **0.3263** | 0.4745 / 0.3785<br>`ProfileExtraTrees`<br>Filter `center15` | PIKAN · SmoothedMAPE 100% |
| **XJTU_B2** | —<br>PIKAN | 1.2774 / 1.0491 | **0.6321** / **0.5487** | **0.9916** / **0.8580** | 0.9344 / 0.8573<br>`ProfileCurveNeighbor3`<br>Filter `center15` | PhysicsKAN 50%<br>Profile KNN-3 18%<br>NeuralFilter 12%<br>PIKAN Opt soft-age 14%<br>PIKAN Medium 6% |
| **XJTU_B3** | —<br>PIKAN | 1.1805 / 1.0190 | **0.7284** / **0.6012** | **0.9162** / **0.7589** | 0.9739 / 0.8238<br>`ProfileExtraTrees` | Full-history TrendKernel 100% |
| **XJTU_B4** | —<br>PIKAN | **0.5471** / **0.4721** | **0.4027** / **0.3945** | 0.7163 / 0.6530 | 0.5409 / 0.4150<br>`ProfileExtraTrees`<br>Filter `center15` | History MLP 46%<br>Profile spline Ridge 19%<br>PIKAN Medium (authors) 7%<br>ProfileExtraTrees 19%<br>TransferRidge 9% |
| **XJTU_B5** | —<br>PIKAN | **1.0821** / **0.6553** | **0.3215** / **0.2655** | 1.2030 / 0.6767 | 0.5392 / 0.4884<br>`ExtraTrees_history`<br>Filter `center15` | Full-history TrendKernel 45%<br>HistGB with physics features 23%<br>NeuralFilter 16%<br>History ExtraTrees 16%<br>profile correction |
| **XJTU_B6** | —<br>PIKAN | **1.4071** / 1.2278 | **0.5059** / **0.3343** | 1.4186 / **1.2260** | 0.5917 / 0.4068<br>`ProfileExtraTrees`<br>Filter `center7` | PhysicsKAN 23%<br>PIKAN Medium (authors) 52%<br>Profile HistGB 25% |
| **TJU_B1** | —<br>PIKAN | **0.7384** / **0.6479** | **0.5614** / **0.5886** | 0.8159 / 0.7796 | 0.8223 / 0.8675<br>`CatBoost_history`<br>Filter `center15` | PhysicsKAN 55%<br>Profile spline Ridge 15%<br>Cycle CatBoost 12%<br>History CatBoost 10%<br>HistGB with physics features 8% |
| **TJU_B2** | —<br>PIKAN | 0.5845 / 0.5089 | **0.3233** / **0.3300** | **0.5688** / **0.4874** | 0.3710 / 0.3918<br>`HistGB_physical`<br>Filter `center15` | ProfileExtraTrees 51%<br>Profile KNN-3 49% |
| **TJU_B3** | —<br>PIKAN | **0.4588** / **0.4262** | **0.3401** / **0.4002** | 0.4981 / 0.5194 | 0.4617 / 0.5297<br>`ProfileSplineRidge`<br>Filter `ema55` | Profile spline Ridge 53%<br>Age spline 4%<br>Profile KNN-1 43% |
| **MIT** | —<br>PIKAN | 0.4242 / **0.1819** | **0.1515** / **0.1230** | **0.3340** / 0.1838 | 0.1714 / 0.1394<br>`HistGB_physical`<br>Filter `center15` | History ExtraTrees 100% |
| **HUST** | —<br>PIKAN | **0.7475** / **0.5272** | **0.4704** / **0.4209** | 0.7801 / 0.5921 | 0.5953 / 0.5230<br>`ExtraTrees_history`<br>Filter `center15` | ProfileCatBoost 29%<br>ProfileExtraTrees 14%<br>Profile KNN-3 21%<br>Profile KNN-1 15%<br>Profile spline Ridge 21% |
| **Overall** | — | 0.6830 / **0.4554** | **0.4335** / **0.3911** | **0.6826** / 0.4914 | 0.5888 / 0.5292 | — |

</details>

<a id="wang-offline"></a>

#### Offline · Wang · PINN4SOH

<details>
<summary>Scores and ensemble weights by group (11)</summary>

The original Wang predictions reproduce ten groups to the reported precision with the original segmentation and MAPE denominator. [Table 2](https://www.nature.com/articles/s41467-024-48779-z/tables/2) For MIT, Table 2 reports 0.74 / 0.65. The 23 rows of Table S6 yield 0.751 / 0.667, which the archived predictions support. The Table 2 result is for reference only. [Table 2](https://www.nature.com/articles/s41467-024-48779-z/tables/2) The abstract reports 0.87% MAPE across test cells and no overall RMSE. The ReCharge summary gives each of eleven groups equal weight. [Abstract](https://doi.org/10.1038/s41467-024-48779-z)

| Group | Paper (test) | Ensemble (validation) | Ensemble (test) | Single model (validation) | Single model (test) | Ensemble members and weights |
|---|---:|---:|---:|---:|---:|---|
| **XJTU_B1** | 0.94 / 0.70<br>PINN4SOH | 0.5250 / 0.3753 | **0.3312** / **0.2950** | **0.4320** / **0.3263** | 0.4745 / 0.3785<br>`ProfileExtraTrees`<br>Filter `center15` | PIKAN · SmoothedMAPE 100% |
| **XJTU_B2** | 1.22 / 1.13<br>PINN4SOH | 1.2774 / 1.0491 | **0.6321** / **0.5487** | **0.9916** / **0.8580** | 0.9344 / 0.8573<br>`ProfileCurveNeighbor3`<br>Filter `center15` | PhysicsKAN 50%<br>Profile KNN-3 18%<br>NeuralFilter 12%<br>PIKAN Opt soft-age 14%<br>PIKAN Medium 6% |
| **XJTU_B3** | 1.00 / 0.86<br>PINN4SOH | 1.1805 / 1.0190 | **0.7284** / **0.6012** | **0.9162** / **0.7589** | 0.9739 / 0.8238<br>`ProfileExtraTrees` | Full-history TrendKernel 100% |
| **XJTU_B4** | 1.05 / 0.71<br>PINN4SOH | **0.5471** / **0.4721** | **0.4027** / **0.3945** | 0.7163 / 0.6530 | 0.5409 / 0.4150<br>`ProfileExtraTrees`<br>Filter `center15` | History MLP 46%<br>Profile spline Ridge 19%<br>PIKAN Medium (authors) 7%<br>ProfileExtraTrees 19%<br>TransferRidge 9% |
| **XJTU_B5** | 1.35 / 1.05<br>PINN4SOH | **1.0821** / **0.6553** | **0.3215** / **0.2655** | 1.2030 / 0.6767 | 0.5392 / 0.4884<br>`ExtraTrees_history`<br>Filter `center15` | Full-history TrendKernel 45%<br>HistGB with physics features 23%<br>NeuralFilter 16%<br>History ExtraTrees 16%<br>profile correction |
| **XJTU_B6** | 0.97 / 0.63<br>PINN4SOH | **1.4071** / 1.2278 | **0.5059** / **0.3343** | 1.4186 / **1.2260** | 0.5917 / 0.4068<br>`ProfileExtraTrees`<br>Filter `center7` | PhysicsKAN 23%<br>PIKAN Medium (authors) 52%<br>Profile HistGB 25% |
| **TJU_B1** | 1.58 / 1.64<br>PINN4SOH | **0.7384** / **0.6479** | **0.5614** / **0.5886** | 0.8159 / 0.7796 | 0.8223 / 0.8675<br>`CatBoost_history`<br>Filter `center15` | PhysicsKAN 55%<br>Profile spline Ridge 15%<br>Cycle CatBoost 12%<br>History CatBoost 10%<br>HistGB with physics features 8% |
| **TJU_B2** | 1.32 / 1.19<br>PINN4SOH | 0.5845 / 0.5089 | **0.3233** / **0.3300** | **0.5688** / **0.4874** | 0.3710 / 0.3918<br>`HistGB_physical`<br>Filter `center15` | ProfileExtraTrees 51%<br>Profile KNN-3 49% |
| **TJU_B3** | 0.79 / 0.80<br>PINN4SOH | **0.4588** / **0.4262** | **0.3401** / **0.4002** | 0.4981 / 0.5194 | 0.4617 / 0.5297<br>`ProfileSplineRidge`<br>Filter `ema55` | Profile spline Ridge 53%<br>Age spline 4%<br>Profile KNN-1 43% |
| **MIT** | 0.74 / 0.65 (reference only)<br>PINN4SOH | 0.4242 / **0.1819** | **0.1515** / **0.1230** | **0.3340** / 0.1838 | 0.1714 / 0.1394<br>`HistGB_physical`<br>Filter `center15` | History ExtraTrees 100% |
| **HUST** | 0.87 / 0.78<br>PINN4SOH | **0.7475** / **0.5272** | **0.4704** / **0.4209** | 0.7801 / 0.5921 | 0.5953 / 0.5230<br>`ExtraTrees_history`<br>Filter `center15` | ProfileCatBoost 29%<br>ProfileExtraTrees 14%<br>Profile KNN-3 21%<br>Profile KNN-1 15%<br>Profile spline Ridge 21% |
| **Overall** | — / 0.87 (reference only) | 0.6830 / **0.4554** | **0.4335** / **0.3911** | **0.6826** / 0.4914 | 0.5888 / 0.5292 | — |

</details>

<a id="yohannes-offline"></a>

#### Offline · Yohannes · PI-EKAN

<details>
<summary>Scores and ensemble weights by group (8)</summary>

Table S4 averages ten runs' errors for the test cells in Table S1. [Supplementary Table S4](https://ars.els-cdn.com/content/image/1-s2.0-S2666546826002545-mmc1.docx) Table S4 reports the mean across eight datasets. [Supplementary Table S4](https://ars.els-cdn.com/content/image/1-s2.0-S2666546826002545-mmc1.docx)

| Group | Paper (test) | Ensemble (validation) | Ensemble (test) | Single model (validation) | Single model (test) | Ensemble members and weights |
|---|---:|---:|---:|---:|---:|---|
| **XJTU (NCM)** | **0.7148** / **0.5942**<br>PI-EKAN | **0.7000** / **0.5485** | 1.4880 / 1.2593 | 0.7152 / 0.5546 | 1.5971 / 1.3453<br>`spline` | `PLS + splines` 92%<br>`quadratic Ridge` 8% |
| **TJU (NCA)** | 0.3365 / 0.2798<br>PI-EKAN | **0.1833** / **0.1682** | **0.2013** / 0.1926 | 0.1908 / 0.1755 | 0.2074 / **0.1913**<br>`MLP` | `PLS + splines` 38.58%<br>`MLP` 37.07%<br>`quadratic Ridge` 13.35%<br>`PLS + RBF` 11% |
| **TJU (NCM_NCA)** | 0.3868 / 0.3890<br>PI-EKAN | **0.2527** / **0.2198** | 0.3706 / 0.3788 | 0.2679 / 0.2731 | **0.2040** / **0.1953**<br>`spline` | `PLS + splines` 42.33%<br>`MLP` 40.67%<br>`IAW-PI-EKAN` 17% |
| **CALCE (LCO)** | 0.5969 / 0.5317<br>PI-EKAN | **0.6770** / **0.5224** | **0.4435** / **0.4012** | 0.7138 / 0.5911 | 0.4788 / 0.4289<br>`CatBoost` | `MLP` 44.66%<br>`quadratic Ridge` 32.34%<br>`CatBoost` 23% |
| **HNEI (NCM_LCO)** | 0.5357 / **0.4504**<br>PI-EKAN | **0.2590** / **0.2700** | **0.4385** / 0.4678 | 0.3078 / 0.3117 | 0.5582 / 0.5558<br>`ridge` | `quadratic Ridge` 49.76%<br>`CatBoost` 26.8%<br>`PLS + splines` 12%<br>`PLS + RBF` 11.44% |
| **SNL (LFP)** | 0.7429 / 0.6707<br>PI-EKAN | **1.3039** / **1.0783** | **0.7150** / **0.6230** | 1.3867 / 1.4160 | 0.8587 / 0.7637<br>`CatBoost` | `IAW-PI-EKAN` 100% |
| **NA-ion** | **0.1763** / **0.1614**<br>PI-EKAN | **0.1160** / **0.0939** | 0.2495 / 0.2394 | 0.2088 / 0.1514 | 0.2847 / 0.2709<br>`spline` | `PLS + splines` 62.87%<br>`MLP` 19.85%<br>`PLS + RBF` 11.28%<br>`PI-MLP` 6% |
| **Stanford (NCA)** | 0.7457 / 0.6486<br>PI-EKAN | **0.4087** / **0.3346** | **0.4195** / **0.3689** | 0.4740 / 0.3836 | 0.5009 / 0.3951<br>`MLP` | `MLP` 58.34%<br>`CatBoost` 26.21%<br>`PI-MLP` 11%<br>`quadratic Ridge` 4.45% |
| **Overall** | **0.5294** / **0.4657** | **0.9264** / **0.6593** | 0.5407 / 0.4914 | 0.9858 / 0.8252 | 0.5862 / 0.5183 | — |

</details>

<!-- article-comparison:end -->

</details>

<details>
<summary>Cell chemistries and possible applications</summary>

<!-- battery-applications:start -->

The datasets use laboratory measurements of individual cells. A match with a commercial product does not establish which cells a fleet operator uses.

<details open>
<summary>Cells studied by Wang, Liu and Peng</summary>

| Dataset | Cell | Example application | Relevance to shared scooters | Sources |
|---|---|---|---|---|
| XJTU, 6 regimes | Lishen 18650, NCM, 2 Ah. Part number unavailable. | Lishen lists 2.6–3.5 Ah 18650 cells for e-bikes. | Supports a six-regime aging comparison. The exact cell in production scooters remains unconfirmed. | [Wang · XJTU protocol](https://wang-fujin.github.io/) · [Lishen · e-bike cells](https://en.lishen.com.cn/content/details_618_2963.html) |
| TJU-1 | Samsung INR18650-35E, NCA, 3.5 Ah per TJU. | Replacement pack for E-Twow GT SE/SL scooters, 48 V, 10.5 Ah. | The replacement pack uses this part number. Fleet specifications need verification. | [Zhu · TJU cells, Methods](https://doi.org/10.1038/s41467-022-29837-w) · [Save My Battery · E-Twow GT SE/SL](https://savemybattery.fr/gb/battery-for-e-twow-gt-se-sl/371-batterie-48v-105ah-e-twow-gt-se-sl-3760357480067.html) |
| TJU-2 | LG INR18650-MJ1, NCM, 3.5 Ah. | Dualtron Thunder scooter battery, 60 V, 35 Ah. | The production scooter uses this cell. Pack-level SoH accuracy remains unknown. | [Zhu · TJU cells, Methods](https://doi.org/10.1038/s41467-022-29837-w) · [MiniMotors · Dualtron Thunder](https://www.minimotors.ph/product/dualtron-thunder-electric-kick-scooter/) |
| TJU-3 | Samsung INR18650-25R, mixed NCM/NCA, 2.5 Ah. | Atom Electric B10 skateboard, 36 V, 90 Wh. | Compare current and temperature profiles before transferring to scooters. | [Zhu · TJU cells, Methods](https://doi.org/10.1038/s41467-022-29837-w) · [Atom · Electric B10](https://www.atomlongboards.com/boards/40406-atom-electric-b10-longboard-skateboard-1000w-single-belt-drive-90wh-li-ion-battery) |
| HUST | A123 Systems APR18650M1-A, LFP, 1.1 Ah. | Five-cell BatterySpace test pack. | Variable discharge profiles help evaluate load sensitivity in LFP fleets. | [Peng · Tables A1–A2](https://www.mdpi.com/1996-1073/19/20/4805#app1-energies-19-04805) · [BatterySpace · A123 pack](https://www.batteryspace.com/Custom-LiFePO4-A123-18650-Battery-16V-1100mAh-17.6Wh-APR18650M1A.aspx) |
| MIT | A123 Systems APR18650M1-A, LFP, 1.1 Ah. | BatterySpace test pack. | MIT varied fast charging. Check chemistry and charging currents against the fleet. | [Peng · Tables A1–A2](https://www.mdpi.com/1996-1073/19/20/4805#app1-energies-19-04805) · [BatterySpace · A123 pack](https://www.batteryspace.com/Custom-LiFePO4-A123-18650-Battery-16V-1100mAh-17.6Wh-APR18650M1A.aspx) |

Zhu et al. reverse the 35E and MJ1 manufacturers in Methods relative to the product specifications. We matched TJU-1 and TJU-2 by part number.

</details>

<details>
<summary>Additional datasets in Yohannes et al.</summary>

| Dataset | Cell | Example application | Relevance to shared scooters | Sources |
|---|---|---|---|---|
| CALCE · LCO | Prismatic CS2 (1.10 Ah) and CX2 (1.35 Ah), LCO. Part numbers unavailable. | CALCE publishes bench cycles for both series. No product identified. | Compares two LCO series. No scooter pack match established. | [CALCE · CS2 and CX2](https://calce.umd.edu/battery-data) |
| HNEI · NCM/LCO | LG Chem ICR18650 C2, mixed NCM/LCO, 2.8 Ah. | HP lists the cell in laptop battery documentation. | Useful for cell variability. Traction loads require separate validation. | [Devie · HNEI experiment](https://doi.org/10.3390/en11051031) · [HP · battery specification](https://h20195.www2.hp.com/v2/getpdf.aspx/c08876027.pdf#page=3) |
| SNL · LFP | A123 Systems APR18650M1-A, LFP, 1.1 Ah. | BatterySpace test pack. | The same model also appears in HUST and MIT. Transfer depends on the fleet chemistry. | [Preger · SNL cells](https://doi.org/10.1149/1945-7111/abae37) · [BatterySpace · A123 pack](https://www.batteryspace.com/Custom-LiFePO4-A123-18650-Battery-16V-1100mAh-17.6Wh-APR18650M1A.aspx) |
| Stanford · NCA | Cylindrical automotive cell with NCA cathode and SiOₓ/graphite anode. Part number unavailable. | Stanford tests at 35 °C under electric vehicle driving profiles. | Supports variable-load experiments. Scooter loads and temperatures need separate checks. | [Geslin · Stanford protocol](https://doi.org/10.1038/s41560-024-01675-8) |
| Na-ion | Sodium-ion 18650, 1.0 Ah. Manufacturer unknown. | The dataset does not identify a production application. | Tests changes in chemistry. Relevant for sodium-ion packs. | [BatteryLife · sodium-ion cells](https://github.com/Ruifeng-Tan/BatteryLife/blob/main/assets/Further_details_of_data_statistics.md) · [Yohannes · dataset sources](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH#4-datasets-and-additional-information) |

Three other Yohannes datasets appear above. NCM corresponds to XJTU, NCA to TJU-1 and NCM_NCA to TJU-3.

</details>

TJU-2 and TJU-1 have the closest product matches. Confirm cell markings and pack topology with the operator. To measure fleet-level accuracy, pair BMS current, voltage and temperature traces from partial charges with independent capacity measurements on the same packs.

<!-- battery-applications:end -->

</details>

## When the operating regime is unknown

This earlier [feature-table experiment](experiments/xjtu_online/README.md) uses no regime labels. Its input representation differs from the charge curves used above.

| Model without regime labels | Validation RMSE / MAPE | Test RMSE / MAPE |
|---|---:|---:|
| TabPFN 57% and CatBoost 43% | 1.4448 / 1.1017 | 0.8955 / 0.7653 |
| Same ensemble with causal smoothing | **1.4299 / 1.0953** | **0.8532 / 0.7441** |
