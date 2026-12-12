# Frozen XJTU configurations

Each directory contains batch-specific recipes. The six JSON files record training cells, selected parameters, weights and validation scores. Compare the SHA-256 values in the frozen manifests with the locked_sha256 column of the score tables. Hash the original file bytes, including line endings.

[Causal](causal/) uses the current and preceding cycles. [Retrospective](retrospective/) uses the complete record. [Transfer ablation](transfer_ablation/) excludes the new PIKAN Opt variant. [Constant-voltage experiment](cv_phase/) tests descriptors of the charging tail.

## Reproduction

[replay.py](../../../benchmarks/replay.py) · [Setup and commands](../../../benchmarks/README.md)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/xjtu/protocol/README.md)
