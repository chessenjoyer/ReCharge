# Separating long-term capacity loss from temporary variation

The filter separates a slowly declining level from a temporary deviation. It resets at the first observation of each cell and after a gap. Validation selected the filter on XJTU-2C and HUST. The other nine groups retained their earlier predictions.

The group RMSE reduction on 2C came from cell 8. On HUST the selected filter lowered RMSE and raised MAPE. Allowing the level to rise slightly improved the group average in a later control. The experiment therefore gives no isolated evidence for enforcing monotonicity.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Filter update

For a new prediction $p_t$, update the persistent level $L_t$ and temporary deviation $R_t$ as follows.

$$
e_t=p_t-L_{t-1}-\rho R_{t-1},\quad d_t=k_D\max(-e_t,0),
$$

$$
L_t=L_{t-1}-d_t,\quad R_t=\rho R_{t-1}+k_R(e_t+d_t),\quad \widehat{SoH}_t=L_t+R_t.
$$

At a reset, set $L_t=p_t$ and $R_t=0$. The unconstrained control uses $d_t=-k_D e_t$. The exponential moving average uses a gain of 0.9. The controls keep the same nine unfiltered groups. Within a group we first average cell errors per seed and then take the median across five seeds.

| Estimator | XJTU-2C | HUST | Mean of 11 groups |
|---|---:|---:|---:|
| Original ensemble | 1.00549 / 0.85806 | 1.64451 / 1.26218 | 0.824148 / 0.735720 |
| Exponential moving average | 1.00322 / 0.85485 | 1.64428 / 1.26215 | 0.823921 / 0.735425 |
| Two states, nonincreasing level | 0.99712 / 0.84662 | 1.64332 / 1.26235 | 0.823279 / 0.734695 |
| Two states, unconstrained level | 0.99594 / 0.84417 | 1.64329 / 1.26224 | 0.823169 / 0.734462 |

Only the nonincreasing version entered the validation-selected pipeline. Both controls were evaluated afterward.

## Saved evidence

[by_group.csv](by_group.csv) · [by_cell.csv](by_cell.csv) · [by_seed.csv](by_seed.csv) · [controls_by_seed.csv](controls_by_seed.csv) · [plans.json](plans.json)

## Reproduction

[peng_damage_filter.py](../../benchmarks/peng_damage_filter.py) · [Setup and commands](../../benchmarks/README.md)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_damage_filter/README.md)
