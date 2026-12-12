# CALCE CS2 | From Arbin exports to a scored charge

The [CS2 benchmark](README.md) uses Type 2 cells CS2_35 through CS2_38, 1.1 Ah prismatic LiCoO₂ cells. The protocol charges at 0.5C to 4.2 V, holds voltage until current falls to 0.05 A and discharges at 1C to 2.7 V.

## Source workbooks

The preparation script downloads about 159 MB from CALCE and verifies each archive's SHA-256 digest. If downloading separately, put the original files in `runs/cs2_raw`. Dates below use day.month.year.

| Archive | Workbooks / sessions | Dates | Samples | Charges | Scored |
|---|---:|---|---:|---:|---:|
| [CS2_35.zip](https://web.calce.umd.edu/batteries/data/CS2_35.zip) | 25 / 24 | 16.08.2010–03.02.2011 | 260 931 | 886 | 880 |
| [CS2_36.zip](https://web.calce.umd.edu/batteries/data/CS2_36.zip) | 26 / 26 | 16.08.2010–02.02.2011 | 269 656 | 976 | 970 |
| [CS2_37.zip](https://web.calce.umd.edu/batteries/data/CS2_37.zip) | 27 / 27 | 16.08.2010–02.02.2011 | 290 998 | 1 043 | 1 036 |
| [CS2_38.zip](https://web.calce.umd.edu/batteries/data/CS2_38.zip) | 28 / 27 | 16.08.2010–03.02.2011 | 297 743 | 1 032 | 1 025 |
| **Total** | **106 / 104** | | **1 119 328** | **3 937** | **3 911** |

## Session reconstruction

1. Read 106 workbooks and remove duplicate sessions to obtain 104 distinct recording sessions. Keep records in acquisition order within a session.
2. Use positive current in steps 2 and 4 and elapsed step time. Sum right-endpoint current times the increment of `Step_Time(s)`, then divide by 3,960 A·s. This gives charge input in units of nominal capacity.
3. Build the target separately from negative current in step 7 and check completion at step 8. A future discharge may supply a retrospective label. Its signals cannot enter the charge features.
4. Predict all 3,937 charges. Keep 16 charges without a discharge and 10 followed by an interrupted discharge in the observable history. Only 3,911 observations have a usable target.

## Meter audit

The calculated input differs from the charge counter by a mean absolute 1.367808 percentage points. For the discharge label the discrepancy is 0.000653 points. Constant-voltage sampling intervals can reach 1,180.89 seconds, so interpreting the charge integral as an exact capacity measurement would be misleading.

For cell protocols see [He et al.](https://doi.org/10.1016/j.jpowsour.2011.08.040), [Xing et al.](https://doi.org/10.1016/j.microrel.2012.12.003) and [Williard et al.](https://doi.org/10.36001/ijphm.2013.v4i1.1437).

## Run from the repository root

```bash
python -m pip install -c constraints-replay.txt -e ".[test]" python-calamine==0.5.4
python -m experiments.cs2_benchmark.prepare --check-meters
python -m pytest -q experiments/cs2_benchmark/test_prepare.py
```

## Files and provenance

- [`prepare.py`](prepare.py)
- [`../charge_transfer/prepare.py`](../charge_transfer/prepare.py)
- [`../charge_transfer/extract.py`](../charge_transfer/extract.py)
- [`test_prepare.py`](test_prepare.py)
- [Detailed original in Russian](https://github.com/chessenjoyer/ReCharge/blob/0baa3b1e9081daaa4741626c47b16d2bb805ec96/experiments/cs2_benchmark/INPUTS.md)
