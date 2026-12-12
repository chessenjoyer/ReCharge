# Architecture selection and the information cutoff

We compared ten configurations on six XJTU batches using Liu's cell splits. The base input contains 16 charge descriptors and an age index. Self-referenced features add 16 differences from the initial observation. History features add lagged values, changes and local averages, for 81 inputs in total.

Online fitting estimates medians and extrema on the training cells. Age is the zero-based source row divided by 200. Offline scaling uses the entire cell record. The full offline protocol also sets age to twice the current index divided by the last index, minus one. Both retrospective variants require future information.

The XJTU screen used validation seeds 42 and 43, 18 epochs for neural models and seed 42 for refitting. On B1 the same HistGB architecture scored 0.814 / 0.633 online and 0.480 / 0.410 offline. The test cells had already informed earlier research.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## XJTU screening results

| Batch | Cells | Online model | Online RMSE / MAPE | Offline model | Offline RMSE / MAPE |
|---|---:|---|---:|---|---:|
| B1 | 2 | HistGB | 0.814 / 0.633 | HistGB | 0.480 / 0.410 |
| B2 | 3 | HistGB | 0.839 / 0.768 | HistGB | 1.150 / 1.144 |
| B3 | 2 | PI-KAN | 1.049 / 0.833 | HistGB | 0.947 / 0.801 |
| B4 | 2 | PI-KAN | 1.542 / 1.224 | HistGB | 0.695 / 0.563 |
| B5 | 2 | HistGB | 0.680 / 0.566 | HistGB | 1.383 / 1.104 |
| B6 | 2 | HistGB | 1.111 / 0.774 | KAN | 0.983 / 0.658 |

## Checks for future information

We truncated every test cell at three points and compared retained values before and after restoring the rest of the record. None of the 246 online prefixes changed. The full-record scaling and relative-age versions each changed at least one observation in every prefix.

The separate Liu loader audit compared the row mask with and without capacity. Including capacity removed 14 rows from four of 82 cells. The online input check uses the finite charge descriptors alone. A label can be required for scoring without determining which observations enter the predictor.

## Saved evidence

[xjtu_b1_b6.csv](../processed_results/architecture_search/xjtu_b1_b6.csv) · [xjtu_validation.csv](../processed_results/architecture_search/xjtu_validation.csv) · [prefix_audit.csv](../processed_results/architecture_search/prefix_audit.csv) · [liu_capacity_filter_audit.csv](../processed_results/architecture_search/liu_capacity_filter_audit.csv)

## Reproduction

[search.py](search.py) · [Setup and commands](README.md)

```bash
python -m benchmarks.search --audit-only --output artifacts/availability_audit
```

## Sources

- [USTC-AI4EEE/PIKAN · dataloader.py#L27-L66](https://github.com/USTC-AI4EEE/PIKAN/blob/c8087c41e2a31831f9f6518fb03858c38e711bee/dataloader/dataloader.py#L27-L66)
- [USTC-AI4EEE/PIKAN · main_our_models_optimize_XJTU.py#L121-L146](https://github.com/USTC-AI4EEE/PIKAN/blob/c8087c41e2a31831f9f6518fb03858c38e711bee/main_our_models_optimize_XJTU.py#L121-L146)
- [10.3390/en19204805](https://doi.org/10.3390/en19204805)
- [10.1038/s41467-024-48779-z](https://doi.org/10.1038/s41467-024-48779-z)
- [wang-fujin/PINN4SOH · Model.py#L216-L260](https://github.com/wang-fujin/PINN4SOH/blob/cc3cc5053caf38f04e0665f7f88cb109144d035e/Model/Model.py#L216-L260)
- [13927/srl-battery-soh · bexp60_strict_tabpfn_cpu_summary.json](https://github.com/13927/srl-battery-soh/blob/27306249f439c68c06bdd0f6a8f9fb23cda8aa7b/results/battery/bexp60_strict_tabpfn_cpu_summary.json)
- [13927/srl-battery-soh · models.py#L27-L65](https://github.com/13927/srl-battery-soh/blob/27306249f439c68c06bdd0f6a8f9fb23cda8aa7b/residual_lab/models.py#L27-L65)
- [13927/srl-battery-soh · bexp60_strict_tabpfn_cpu.py](https://github.com/13927/srl-battery-soh/blob/27306249f439c68c06bdd0f6a8f9fb23cda8aa7b/experiments/bexp60_strict_tabpfn_cpu.py)
- [huggingface.co](https://huggingface.co/Prior-Labs/tabpfn_3)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/benchmarks/ARCHITECTURE_SEARCH.md)
