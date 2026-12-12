# Attention and direction penalties on XJTU

The study compares CNN–Transformer with and without CBAM and a GRU with and without a direction penalty. These are adaptations of the cited methods to the Peng inputs and splits.

The plain CNN–Transformer improved on the two reference methods in R2.5 and R3. On 2C it scored 0.8972 / 0.6942 against 0.8345 / 0.6437 for the local Peng replay. The best entry in a test row is descriptive. Component selection uses validation cells.

Error pairs give RMSE in percentage points of SoH and MAPE in percent.

## Saved evidence

[XJTU-2C](XJTU-2C/test.csv) · [XJTU-3C](XJTU-3C/test.csv) · [XJTU-R2.5](XJTU-R2.5/test.csv) · [XJTU-R3](XJTU-R3/test.csv) · [XJTU-RW](XJTU-RW/test.csv) · [XJTU-satellite](XJTU-satellite/test.csv)

## Reproduction

[peng_charge_articles.py](../../benchmarks/peng_charge_articles.py) · [Setup and commands](../../benchmarks/README.md)

Run from the repository root after preparing the input files.

```bash
python -m benchmarks.peng_charge_articles --sources artifacts/article_sources --reference artifacts/soh_peng_full_20261201 --output artifacts/peng_charge_articles --predictions artifacts/peng_charge_predictions --device cuda --epochs 200 --groups XJTU-2C XJTU-3C XJTU-R2.5 XJTU-R3 XJTU-RW XJTU-satellite
```

## Sources

- [10.1016/j.est.2026.124183](https://doi.org/10.1016/j.est.2026.124183)
- [10.3390/batteries12100414](https://doi.org/10.3390/batteries12100414)
- [www.mdpi.com](https://www.mdpi.com/article/10.3390/batteries12100414/s1)
- [10.3390/en19204805](https://doi.org/10.3390/en19204805)

[Original research notes in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/processed_results/peng_charge_articles/README.md)
