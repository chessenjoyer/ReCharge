# Running the SoH benchmarks

The repository contains several experimental protocols. Start with the one that matches the prediction time, labels and test cells of interest. Commands below run from the project root. [Project setup](../README.md) · [Results index](../processed_results/README.md) · [Notebooks](../Notebooks/README.md)

## Replay saved results

```bash
python -m benchmarks.reproduce
```

This command works from saved records. It cannot replace a refit on the original measurements. For the charge-integral experiments, start with the dedicated protocols for [XJTU](../experiments/benchmark26/README.md) and [CALCE CS2](../experiments/cs2_benchmark/README.md).

## Compare estimators on the Peng split

The selection step reads validation candidates. The scoring step applies each frozen plan to held-out cells. Run both from the same checkout.

```bash
python -m benchmarks.peng_online_selection --stage select --output runs/peng_selection
python -m benchmarks.peng_online_selection --stage score --output runs/peng_selection
```

Compare the generated table with the [saved scores](../processed_results/peng_online_selection/comparison.csv). This family uses 16 charge descriptors and prior observations. The raw-current experiment has a different feature budget.

## Full refit

A training run requires local datasets, upstream code and any requested pretrained weights. List the stages and verify the paths before training. The last line launches the full CUDA run.

```bash
python -m pip install -e ".[plots,report,tabpfn,tabm,ncm,linear-tree]"
python -m benchmarks.full_run --workspace . --output artifacts/full_run --list
python -m benchmarks.full_run --workspace . --output artifacts/full_run --device cuda
```

[Stage definitions](stages.py) describe the inputs and outputs. The [runner](full_run.py) accepts a subset of stages via `--steps`. The [refit results](../processed_results/full_refit/README.md) distinguish Liu's matched rows from the Yohannes NCM protocol.

## How to read the experiments

| Study question | Guide |
|---|---|
| Can the scaler or age index expose future observations? | [Preprocessing controls](COMPARISONS.md) |
| What did the search vary? | [Architecture selection](ARCHITECTURE_SEARCH.md) |
| What do early-cycle deviations add? | [Causal features](PENG_CAUSAL.md) |
| Does the larger pool help? | [24 candidates](PENG_TUNED.md) |
| Which article used which target? | [Literature](SOH_LITERATURE_2024_2026.md) |
| How are models combined? | [Weight selection](../processed_results/peng_cnn_blend/README.md) |

## Sources

- [13927/srl-battery-soh](https://github.com/13927/srl-battery-soh/tree/27306249f439c68c06bdd0f6a8f9fb23cda8aa7b)
- [wang-fujin/PINN4SOH](https://github.com/wang-fujin/PINN4SOH/tree/cc3cc5053caf38f04e0665f7f88cb109144d035e)
- [USTC-AI4EEE/PIKAN](https://github.com/USTC-AI4EEE/PIKAN/tree/c8087c41e2a31831f9f6518fb03858c38e711bee)
- [zackjohan/IAW-PI-EKAN-for-SOH](https://github.com/zackjohan/IAW-PI-EKAN-for-SOH/tree/40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa)
- [USTC-AI4EEE/PGKAN](https://github.com/USTC-AI4EEE/PGKAN/tree/ab77ef14edc4b0c4cafa65771b834950a4292fb4)
- [huggingface.co](https://huggingface.co/Prior-Labs/tabpfn_3)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/benchmarks/README.md)
