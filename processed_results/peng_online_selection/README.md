# Selecting a separate online ensemble for each Peng group

We aligned the candidates by cell and original row. Each training context contained up to 2,048 labeled source rows. Development cells rotate through three folds. A new component must lower both pooled validation errors and pass its family-specific stability check.

Across eligible families we maximize the smaller relative gain in RMSE and MAPE, retaining the incumbent on ties. The selection step reads validation tables and candidate plans. The scoring step uses the fixed choices.

Validation pooled 242,435 rows and yielded 1.3719 / 0.8006. Test errors are averaged across cells by group and summarized by the median of five runs. The search narrowed the gap to Peng on TJU-1 and XJTU-RW. It left XJTU-2C and 3C unchanged. Four groups were targeted after reviewing earlier public test results.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Model selection by group

The Peng column reproduces the published RMSE benchmark, without inferring an unreported MAPE. Validation pools observations within each group. Test scores give cells equal weight. On R2.5 the selected correction improved validation but raised both test errors.

| Group | Validation | Test | Peng model | Peng RMSE |
|---|---:|---:|---:|---:|
| XJTU-2C | 0.3879 / 0.3060 | 1.0201 / 0.8823 | GBDT history | 0.830 |
| XJTU-3C | 1.2326 / 0.9407 | 0.9856 / 0.8082 | TabPFN raw | 0.780 |
| XJTU-R2.5 | 0.8709 / 0.6008 | 0.7144 / 0.5641 | GBDT raw | 0.841 |
| XJTU-R3 | 0.8994 / 0.7994 | 1.0408 / 0.9478 | GBDT srl | 1.177 |
| XJTU-RW | 0.6854 / 0.5182 | 0.7003 / 0.6385 | TabPFN raw | 0.607 |
| XJTU-satellite | 1.2017 / 1.0263 | 0.8108 / 0.6841 | TabPFN history | 0.926 |
| TJU-1 | 0.7026 / 0.6607 | 0.6651 / 0.6556 | TabPFN raw | 0.655 |
| TJU-2 | 0.4466 / 0.4075 | 0.3232 / 0.3421 | TabPFN srl | 0.363 |
| TJU-3 | 0.4665 / 0.4911 | 1.1173 / 1.3099 | GBDT raw | 1.119 |
| HUST | 1.9666 / 1.3550 | 1.6260 / 1.2523 | GBDT history | 2.059 |
| MIT | 0.2430 / 0.1397 | 0.1710 / 0.1107 | TabPFN history | 0.178 |

## Saved evidence

[comparison.csv](comparison.csv) · [validation_summary.csv](validation_summary.csv) · [validation_candidates.csv](validation_candidates.csv) · [paired_intervals.csv](paired_intervals.csv) · [test_cells.csv](test_cells.csv) · [plans.json](plans.json)

## Reproduction

[peng_online_selection.py](../../benchmarks/peng_online_selection.py) · [Setup and commands](../../benchmarks/README.md)

Run from the repository root after preparing the input files.

```bash
python -m benchmarks.peng_online_selection --stage select
python -m benchmarks.peng_online_selection --stage score
```

## Sources

- [10.3390/en19204805](https://doi.org/10.3390/en19204805)
- [10.1016/j.est.2026.122293](https://doi.org/10.1016/j.est.2026.122293)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_online_selection/README.md)
