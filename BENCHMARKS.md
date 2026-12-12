# Comparisons with published battery studies

[Current charge-curve study](README.md) · [Protocol guide](GUIDE.md) · [Published values](processed_results/selections/published_article_metrics.csv)

Several papers use the same cell families but define the target, available history and retained records differently. Read each table within its protocol. Online estimates use information available up to the stated prediction time. The offline comparisons below reproduce retrospective preprocessing, including full-series statistics where applicable. These results cannot establish prospective performance.

## Methods and group scores

<!-- article-groups:start -->

### Protocol alignment

| Comparison | Shared data or protocol | Interpretation |
|---|---|---|
| Peng, online | 11 groups, 82 test cells, 68 119 cycles. Pipeline B uses training-cell scaling and divides the retained record index by 200. | Average across cells, then take the median of five runs. [Table 10](https://www.mdpi.com/1996-1073/19/20/4805#energies-19-04805-t010) gives RMSE only. [Our refit](processed_results/full_suite/peng_article_refit.csv) also gives MAPE. |
| Liu PIKAN and Wang PINN4SOH | All 11 development and test cell lists agree. Both comparisons use 66 751 matched cycles with matching SoH targets. | The original networks were refitted at seed 42 with full-record preprocessing. ReCharge uses available history. The comparison therefore changes both model and information access. [Audit](processed_results/full_suite/online_authors.csv) |
| Liu checkpoint | Predictions matched by cell, cycle and SoH. | This [archived checkpoint](processed_results/full_suite/matched_liu_checkpoint.csv) is an additional local check. The paper column uses only [published values](processed_results/selections/published_article_metrics.csv). |
| Zhao PGKAN | The [refit](processed_results/author_refit/pgkan_online.csv) uses four public code splits with batches pooled within XJTU and TJU. | TJU has 104 development and 26 test cells in code versus 105 and 25 in [Supplementary Table I](https://ars.els-cdn.com/content/image/1-s2.0-S2352152X26044324-mmc1.pdf). Batch 3 has two test cells in code and one in the supplement. |
| Yohannes IAW-PI-EKAN | Offline test targets match the [archive](processed_results/yohannes_chemistries/matched_offline.csv) on eight datasets. | Table S4 averages ten individual errors. We score the averaged prediction separately and distinguish [before and after charging](processed_results/online_neural_blends/comparisons.csv). |

**XJTU-2C (XJTU B1).** On the same two test cells, Peng scores 750 cycles. Matching Liu leaves 732 cycles. The corresponding ReCharge models score 1.0201 pp on the first set and 1.0220 pp on the second. Both sides within each local comparison use identical rows. [Peng](README.md#peng-online) · [Liu](processed_results/online_neural_blends/comparisons.csv)

Wang's [Table 2](https://www.nature.com/articles/s41467-024-48779-z/tables/2) reports test errors. We also checked the [mean errors of ten archived runs](processed_results/author_refit/wang_archive.csv). Wang's offline scorer splits records at SoH jumps and divides absolute errors by predictions for MAPE. The MIT score is for context because the article and supplement disagree. [Scoring audit](processed_results/selections/wang_paper_scoring.csv)

The before-charge Yohannes variant uses records through cycle t−1. The after-charge variant includes cycle t. [Validation details](processed_results/online_neural_blends/capacity_curves.csv) · [Model selection](README.md#how-the-papers-selected-models)

<!-- article-groups:end -->

## Offline replication of the PIKAN comparison

These historical tables include results from exploratory searches on previously examined cohorts. Treat the observed minima as descriptive. They cannot serve as validation-selected estimates for unseen cells.

<!-- benchmark-table:start -->

| Group | ReCharge components | Models | Table 7.1 minima | ReCharge | Error reduction |
|---|---|---:|---:|---:|---:|
| XJTU B1 | PIKAN · SmoothedMAPE | 1 | 0.39 / 0.31 | **0.3312 / 0.2950** | 15.1% / 4.9% |
| XJTU B2 | PhysicsKAN 50% + Profile KNN-3 18% + NeuralFilter 12% + PIKAN Opt soft-age 14% + PIKAN Medium 6% | 5 | 0.93 / 0.85 | **0.6321 / 0.5487** | 32.0% / 35.5% |
| XJTU B3 | Full-history TrendKernel | 1 | 0.80 / 0.66 | **0.7284 / 0.6012** | 8.9% / 8.9% |
| XJTU B4 | History MLP 46% + Profile spline Ridge 19% + PIKAN Medium (authors) 7% + ProfileExtraTrees 19% + TransferRidge 9% | 5 | 0.59 / 0.50 | **0.4027 / 0.3945** | 31.7% / 21.1% |
| XJTU B5 | Full-history TrendKernel 45% + HistGB with physics features 23% + NeuralFilter 16% + History ExtraTrees 16% + profile correction | 5 | 0.93 / 0.77 | **0.3215 / 0.2655** | 65.4% / 65.5% |
| XJTU B6 | PhysicsKAN 23% + PIKAN Medium (authors) 52% + Profile HistGB 25% | 3 | 0.66 / 0.43 | **0.5059 / 0.3343** | 23.3% / 22.3% |
| TJU B1 | PhysicsKAN 55% + Profile spline Ridge 15% + Cycle CatBoost 12% + History CatBoost 10% + HistGB with physics features 8% | 5 | 0.97 / 0.88 | **0.5614 / 0.5886** | 42.1% / 33.1% |
| TJU B2 | ProfileExtraTrees 51% + Profile KNN-3 49% | 2 | 1.20 / 1.18 | **0.3233 / 0.3300** | 73.1% / 72.0% |
| TJU B3 | Profile spline Ridge 53% + Age spline 4% + Profile KNN-1 43% | 3 | 0.51 / 0.54 | **0.3401 / 0.4002** | 33.3% / 25.9% |
| MIT | History ExtraTrees | 1 | 0.67 / 0.59 | **0.1515 / 0.1230** | 77.4% / 79.2% |
| HUST | ProfileCatBoost 29% + ProfileExtraTrees 14% + Profile KNN-3 21% + Profile KNN-1 15% + Profile spline Ridge 21% | 5 | 0.66 / 0.57 | **0.4704 / 0.4209** | 28.7% / 26.2% |

<!-- benchmark-table:end -->

## NCM by regime

<!-- ncm-regime-table:start -->

| Regime | Cells / cycles | IAW-PI-EKAN | E-KAN | ReCharge pooled | ReCharge with 3C adaptation | Reduction vs PI-EKAN |
|---|---:|---:|---:|---:|---:|---:|
| 2C | 2 / 809 | 0.6911 / 0.5219 | 0.7552 / 0.5562 | 0.5705 / 0.4801 | 0.5705 / 0.4801 | 17.4% / 8.0% |
| 3C | 2 / 572 | 0.5600 / 0.4907 | 0.6960 / 0.6041 | 0.6964 / 0.6408 | 0.4718 / 0.4035 | 15.7% / 17.8% |
| R2.5 | 2 / 1155 | 0.7215 / 0.6359 | 0.8899 / 0.7584 | 0.4450 / 0.3773 | 0.4450 / 0.3773 | 38.3% / 40.7% |
| NCM, full test set | 6 / 2536 | 0.6784 / 0.5668 | 0.8074 / 0.6591 | 0.5508 / 0.4695 | 0.4942 / 0.4160 | 27.1% / 26.6% |

<!-- ncm-regime-table:end -->

[Original protocol notes and Russian tables](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/BENCHMARKS.md)
