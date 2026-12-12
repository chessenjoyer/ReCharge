from itertools import product

import numpy as np
import pandas as pd
import pytest

from .lock import select_mae, selection
from .score import evaluate
from .signals import feature_rows, history, labels
from .source import FOLDS, PLAN, ROOT, TEST


def cycle(number):
    return pd.DataFrame(dict(row=number, session=0, step=[2,2,4,4,7,7,8], txt=0,
                             t=[10.,20.,2.,4.,5.,15.,1.], i=[.65,.65,.3,.2,-1.,-1.,0.],
                             v=[3.5,4.2,4.2,4.2,3.8,2.7,3.1]))


def test_causal_signals_and_uncensored_discharge():
    data = pd.concat([cycle(i) for i in range(25)], ignore_index=True)
    before = history(feature_rows(data))
    data.loc[data.step == 7, "i"] *= 1000
    data.loc[data.row >= 12, "v"] += .25
    after = history(feature_rows(data))
    pd.testing.assert_frame_equal(before.iloc[:12], after.iloc[:12], check_exact=True)
    assert not any("temp" in s for s in before)
    assert len(labels(data)) == 25
    np.testing.assert_allclose(labels(data), 15000./3600./PLAN["nominal_ah"])


def test_open_discharge_kept_as_charge_only():
    frame = cycle(1).iloc[:-1]
    assert len(feature_rows(frame)) == 1
    assert labels(frame).empty


def test_roster_and_wrong_validation_cells():
    assert not set(FOLDS) & set(TEST)
    assert sorted(FOLDS.values()) == [0,0,1,1,2,2]
    frame = pd.DataFrame(index=pd.Index([*FOLDS, *TEST], name="cell"))
    with pytest.raises(ValueError, match="validation roster"):
        selection(frame, np.ones(len(frame)))


def test_mae_grid_matches_brute_force():
    x = pd.DataFrame(np.random.default_rng(42).normal(size=(6, 3)),
                     columns=["balance_60", "a", "b"], index=pd.Index(list("abaabb"), name="cell"))
    y = np.linspace(.7, 1., len(x))
    grid = np.array([(a, b, 100-a-b) for a,b in product(range(101), repeat=2) if a+b<=100])/100
    err = np.abs(grid @ x.to_numpy().T - y)
    assert select_mae(x, y)["mae_pp"] == pytest.approx(100 * err.mean(axis=1).min())


def test_forecast_archive():
    scores, summary = evaluate(ROOT / "results")
    expected = pd.read_csv(ROOT / "results" / "summary.csv")
    pd.testing.assert_frame_equal(summary.reset_index(), expected, rtol=0., atol=1e-9)
    assert set(scores.cell) == set(TEST)
    assert set(scores.seed) == set(PLAN["seeds"])


def test_xjtu_projection():
    from .transfer import score

    folder = ROOT / "transfer_results"
    scores, summary = score(folder)
    expected = pd.read_csv(folder / "summary.csv")
    pd.testing.assert_frame_equal(summary.reset_index(), expected, rtol=0., atol=1e-9)
    assert set(scores.cell) == set(TEST)
    assert set(scores.seed) == set(PLAN["seeds"])
