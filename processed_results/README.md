# Reading the saved SoH results

Each folder records a specific experiment. The same test cells can occur in several studies, with different information available at prediction time. Read the protocol before comparing scores. The current [end-of-charge XJTU study](../experiments/benchmark26/README.md) and [CALCE CS2 study](../experiments/cs2_benchmark/README.md) have separate results.

## Start with the protocol

| Protocol | Main comparison | What changes |
|---|---|---|
| Peng | [Selection](peng_online_selection/README.md) | Separate ensembles across 11 groups |
| Liu | [Table 7.1](benchmark_table71.md) | Published MAPE uses predicted SoH in the denominator |
| Wang, Liu and Zhao | [Refits](author_refit/README.md) | Author loaders, initializations and pair construction |
| Yohannes | [Eight chemistries](yohannes_chemistries/README.md) | Before-charge and after-charge inputs |
| Complete histories | [Retrospective results](full_history/README.md) | Future measurements can enter preprocessing |

For a matched study, preserve the original cell list, observation mask, target definition and aggregation order. Use the [benchmark guide](../benchmarks/README.md) for replay and training commands.

## Experiment index

- [Which candidates entered the Peng ensembles?](architecture_search/peng_tuned_diagnostics.md)
- [Refitting the original neural implementations](author_refit/README.md)
- [Comparison with Liu's Table 7.1](benchmark_table71.md)
- [Retrospective estimates from complete cell records](full_history/README.md)
- [Refitting fixed Liu and Yohannes configurations](full_refit/README.md)
- [Cross-study controls and matched splits](full_suite/README.md)
- [Retrospective comparison against two reference thresholds](history_guard/README.md)
- [Review of the PIKAN evaluation protocol](neural_benchmark/methodology_review.md)
- [Neural comparisons across XJTU, TJU, MIT and HUST](neural_benchmark/neural_benchmark_report.md)
- [Network size and online ensemble selection](online_neural_blends/README.md)
- [Early-cycle reference features on new cells](peng_candidates/README.md)
- [Capacity scaling on XJTU-2C](peng_capacity_plateau/README.md)
- [Causal smoothing of charge-based estimates](peng_causal_stack/README.md)
- [Cross-cell augmentation at similar SoH](peng_cell_mixup/README.md)
- [Attention and direction penalties on XJTU](peng_charge_articles/README.md)
- [Charge allocation across constant-current and constant-voltage phases](peng_charge_partition/README.md)
- [Selecting CNN ensemble weights on validation cells](peng_cnn_blend/README.md)
- [Why did CNN validation gains disappear on 3C and satellite?](peng_cnn_stability/README.md)
- [Separating long-term capacity loss from temporary variation](peng_damage_filter/README.md)
- [A single monotone charge indicator](peng_health_marker/README.md)
- [Ridge estimates of cycle-to-cycle changes](peng_increment_observer/README.md)
- [Estimating SoH from the first 0.1 Ah](peng_initial_charge/README.md)
- [Correcting deviations from a local SoH trend](peng_innovation_filter/README.md)
- [Liu architectures on the online Peng split](peng_liu_online/README.md)
- [Early stopping and longer training for Liu architectures](peng_liu_online_early_stopping/README.md)
- [Separating local regression from smoothing on XJTU-2C](peng_online_ablation/README.md)
- [Similarity weighting across six Peng groups](peng_online_challenge/README.md)
- [Where the XJTU-2C gap arises](peng_online_challenge/xjtu_2c/README.md)
- [Refining group-specific online estimates](peng_online_refinement/README.md)
- [Selecting a separate online ensemble for each Peng group](peng_online_selection/README.md)
- [Wear dynamics and reversible variation on the Peng split](peng_physics_final/README.md)
- [Transferring a residual calibration curve across cells](peng_residual_calibration/README.md)
- [Equal-cell weighting for additive boosting](peng_robust_boost/README.md)
- [Network width on XJTU-2C](peng_sequence_capacity/README.md)
- [Adding TabM to the Peng ensembles](peng_tabm/README.md)
- [Validation gains on five difficult groups](peng_validation_challenger/README.md)
- [Within-cell and between-cell regression](peng_within_cell/README.md)
- [Correcting an age trend on the Zhao PGKAN split](pgkan_age_residual/README.md)
- [IAW-PI-EKAN and E-KAN on XJTU/NCM](pi_ekan/README.md)
- [Cell-level validation for PIKAN Opt](validation_upgrade_report.md)
- [Training-budget and implementation checks for XJTU](xjtu/batch_improvement/xjtu_batch_report.md)
- [Frozen XJTU configurations](xjtu/protocol/README.md)
- [Shared training across the six XJTU batches](xjtu/xjtu_transfer_report.md)
- [Eight chemistry-specific Yohannes benchmarks](yohannes_chemistries/README.md)

## Saved evidence

[benchmark_table71.csv](benchmark_table71.csv) · [published_table71.csv](published_table71.csv) · [validation_protocols.csv](validation_protocols.csv)

## Reproduction

[reproduce.py](../benchmarks/reproduce.py) · [Setup and commands](../benchmarks/README.md)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/README.md)
