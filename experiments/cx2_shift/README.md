# CALCE CX2 | Shift in load and temperature

**Chronology warning.** The first experiment ordered CX2_4 logs by the dates in the filenames. Archive metadata make that order ambiguous. Use the [independent-session analysis](../benchmark26/README.md) for conclusions about online operation. CX2_8 was unaffected by this ordering problem.

The first run applied models fitted on 0.5C and 1C cells to CX2_8 at high discharge current and CX2_4 at varying temperature. A 232,029-second logging gap on CX2_4 inflated the integrated input to 14.49 nominal charges. Limiting the contribution of a single sampling interval to 120 seconds reduced this to 0.94. That cap is a sensitivity test. It needs independent validation.

When each log is treated independently, the local tree scores 8.3391 / 9.4041 against 10.5716 / 11.0611 for BalanceNetwork. Under the capped integration variant the scores are 8.2628 / 9.3778 and 10.6215 / 11.1416. The ordering differs from the original run, which is why the session boundary matters.

Unless labeled otherwise, paired scores give RMSE in SoH percentage points followed by MAPE in percent.

## Run from the repository root

For training, supply the external data and model sources at the paths used below. See the [data guide](../../Data/README.md).

```bash
python -m experiments.cx2_shift.score
python -m pytest -q experiments/cx2_shift
```

```bash
python -m experiments.cx2_shift.source --data runs/cx2_raw_shift
python -m experiments.cx2_shift.signals --data runs/cx2_raw_shift
python -m experiments.cx2_shift.fit --train runs/cx2_data --data runs/cx2_raw_shift
python -m experiments.cx2_shift.gap --data runs/cx2_raw_shift
python -m experiments.cx2_shift.review --train runs/cx2_data --data runs/cx2_raw_shift
python -m experiments.cx2_shift.refit_gap --train runs/cx2_data --data runs/cx2_raw_shift
python -m experiments.cx2_shift.score --data runs/cx2_raw_shift --out runs/cx2_shift
```

## Files and provenance

- [`protocol.json`](protocol.json)
- [`results/plan.json`](results/plan.json)
- [`results/coverage.csv`](results/coverage.csv)
- [`results/summary.csv`](results/summary.csv)
- [`results/by_seed.csv`](results/by_seed.csv)
- [`../long_holdout/README.md`](../long_holdout/README.md)
- [`sensitivity.json`](sensitivity.json)
- [`signals.py`](signals.py)
- [`results/gaps.csv`](results/gaps.csv)
- [`results/review.csv`](results/review.csv)
- [`sources.json`](sources.json)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/cx2_shift/README.md)
