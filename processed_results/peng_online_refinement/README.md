# Refining group-specific online estimates

Compared with the Holt-filtered ensemble, the selected refinements reduced the group mean from 0.8349 / 0.7430 to 0.8241 / 0.7357. Five groups improved on both metrics and six retained the reference.

The refined model beat the local Peng replay on both errors in six of eleven groups. This comparison uses matched cells and medians across five runs. The replay and published minima are different references.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[comparison.csv](comparison.csv) · [by_seed.csv](by_seed.csv) · [validation_cells.csv](validation_cells.csv) · [plans.json](plans.json)

## Reproduction

[peng_refinement.py](../../benchmarks/peng_refinement.py) · [Setup and commands](../../benchmarks/README.md)

## Sources

- [10.1109/LSMC.2026.3739153](https://doi.org/10.1109/LSMC.2026.3739153)
- [10.1016/j.est.2024.111649](https://doi.org/10.1016/j.est.2024.111649)
- [athene-forschung.unibw.de](https://athene-forschung.unibw.de/doc/148860/148860.pdf#page=7)
- [jchen2020.net](https://jchen2020.net/pubs/j_lsmc2026-p.pdf)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_online_refinement/README.md)
