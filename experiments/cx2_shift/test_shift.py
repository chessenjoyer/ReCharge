import numpy as np
import pandas as pd

from experiments.long_holdout.signals import feature_rows
from experiments.long_holdout.source import FOLDS, TEST as PREVIOUS
from .gap import capped
from .score import evaluate
from .signals import phases
from .source import PLAN, ROOT, TEST


def test_roster():
    assert not set(TEST).intersection([*FOLDS, *PREVIOUS])
    assert PLAN["main"] == {"balance_240": 1.0}
    assert PLAN["train"] == list(FOLDS)
    assert PLAN["seeds"] == list(range(5))


def test_repeated_program_is_split_before_discharge():
    cycle = pd.DataFrame(dict(step=[1, 2, 4, 5, 6, 7, 8, 11, 12, 6, 7, 8, 11, 12],
                              session=0, cycle=1, t=1., v=4., i=.5))
    full = phases(cycle)
    assert full.loc[full.step == 7, "row"].tolist() == [1, 2, 3]
    altered = cycle.copy()
    altered.loc[altered.step.isin([4, 11]), "i"] = -4000.
    pd.testing.assert_frame_equal(feature_rows(full), feature_rows(phases(altered)), check_exact=True)


def test_gap_only_changes_integral():
    raw = pd.DataFrame(dict(step=2, row=0, t=[0.,60.,420.], v=[3.5,4.,4.1], i=.65))
    x, audit = capped(raw)
    assert audit.affected_intervals.sum() == 1
    assert x.seconds.iloc[0] == 420.
    np.testing.assert_allclose(x.q.iloc[0], 180 * .65 / (3600 * 1.35))


def test_replay():
    detail, summary = evaluate(ROOT / "results")
    expected = pd.read_csv(ROOT / "results" / "summary.csv")
    pd.testing.assert_frame_equal(summary.reset_index(), expected, rtol=0., atol=1e-9)
    assert set(detail.cell) == set(TEST)
    counts = pd.read_csv(ROOT / "results" / "coverage.csv")
    assert (counts.predicted == counts[["no_discharge", "one_sample", "missing_completion", "scored"]].sum(axis=1)).all()
