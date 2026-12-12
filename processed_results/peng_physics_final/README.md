# Wear dynamics and reversible variation on the Peng split

The model separates accumulated wear from a reversible adjustment. We compared learning the wear rate with and without a nonnegativity constraint and kept a separate filter control.

The validation-selected pipeline scored 0.8233 / 0.7347 against 0.8662 / 0.7529 for the matched Peng replay. Both errors were lower on six of eleven groups. The [filter controls](../peng_damage_filter/README.md) show that the full difference cannot be credited to monotonicity.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[comparison.csv](comparison.csv) · [by_seed.csv](by_seed.csv) · [neural_epochs.csv](neural_epochs.csv) · [validation_cells.csv](validation_cells.csv) · [plans.json](plans.json)

## Reproduction

[peng_refinement.py](../../benchmarks/peng_refinement.py) · [peng_damage_filter.py](../../benchmarks/peng_damage_filter.py) · [Setup and commands](../../benchmarks/README.md)

## Sources

- [10.3390/en19204805](https://doi.org/10.3390/en19204805)
- [10.1038/s41467-024-48779-z](https://doi.org/10.1038/s41467-024-48779-z)
- [10.1016/j.est.2026.120860](https://doi.org/10.1016/j.est.2026.120860)
- [10.3390/en17071679](https://doi.org/10.3390/en17071679)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_physics_final/README.md)
