# SoH experiment index

This folder documents earlier comparisons with Liu, Peng and Yohannes. Start with the [benchmark guide](../../benchmarks/README.md) for the current full refit and [published outputs](../../processed_results/README.md) to review results. The [data guide](../../Data/README.md) covers external inputs. The [model guide](../../soh/README.md) describes the shared code.

## Which protocol answers which question?

- [Liu, PIKAN](https://doi.org/10.1016/j.est.2026.120860) provides the Table 7.1 comparison. The [table driver](../../soh/liu/pikan_table71.py) implements the reproduction. Full-cell normalization can use information from later records. Keep results from this setting separate from operational estimates.
- [Peng, Wang and Zhang](https://doi.org/10.3390/en19204805) compare descriptors available at charge completion. The [16-descriptor replay](../online_comparisons/README.md) gives a six-regime RMSE of 0.7430 percentage points for the filtered ensemble.
- [Yohannes, IAW-PI-EKAN](https://doi.org/10.1016/j.egyai.2026.100928) motivates the matched-input check in [charge_pinn](../charge_pinn/README.md). The reference capacity, charge window and training pairs all affect the comparison.

The [full-charge benchmark](../benchmark26/README.md) uses additional signal samples. Its performance should be compared only with models given those same measurements. Full refits need upstream repositories and datasets, while the result tables can be inspected without downloading the raw archives.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```bash
python -m pip install -e ".[test,plots]"
python -m pytest
python -c "import torch; print(torch.cuda.is_available())"
```

```bash
python dataloader/prepare_sources.py
python -m soh.liu.pikan_table71
```

```bash
python -m benchmarks.refit --output artifacts/full_refit
```

## Files and provenance

- [`../../processed_results/final_replay/liu.csv`](../../processed_results/final_replay/liu.csv)
- [`../../soh/liu/pikan_full_history.py`](../../soh/liu/pikan_full_history.py)
- [`../../soh/yohannes/xjtu_piekan_matched_benchmark.py`](../../soh/yohannes/xjtu_piekan_matched_benchmark.py)
- [`../../soh/xjtu/xjtu_peng2026_benchmark.py`](../../soh/xjtu/xjtu_peng2026_benchmark.py)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/soh/README.md)
