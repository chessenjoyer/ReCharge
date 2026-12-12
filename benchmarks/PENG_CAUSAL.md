# Peng protocol with causal trend features

Estimate current-cycle SoH after the charge segment ends. The 17 raw inputs are the 16 Wang descriptors and the zero-based row index divided by 200. The 65 trend inputs add fast and slow exponential means with spans 5 and 25 and the deviation of each slow mean from its starting level.

The group mean fell from 1.0682 / 0.9757 to 0.8552 / 0.7607. Both metrics fell in seven of eleven groups. A separate fixed radial-basis regression improved both errors in nine groups when a directional penalty was enabled. These comparisons use different controls.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[peng_causal_summary.csv](../processed_results/architecture_search/peng_causal_summary.csv) · [peng_causal_weights.csv](../processed_results/architecture_search/peng_causal_weights.csv) · [peng_causal_physics.csv](../processed_results/architecture_search/peng_causal_physics.csv)

## Reproduction

[peng_causal.py](peng_causal.py) · [Setup and commands](README.md)

Run from the repository root after preparing the input files.

```bash
python -m benchmarks.peng_causal --output artifacts/peng_causal
python -m benchmarks.peng_causal --output artifacts/peng_causal_ablation --physics-ablation
```

## Sources

- [10.3390/en19204805](https://doi.org/10.3390/en19204805)
- [10.1038/s41467-024-48779-z](https://doi.org/10.1038/s41467-024-48779-z)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/benchmarks/PENG_CAUSAL.md)
