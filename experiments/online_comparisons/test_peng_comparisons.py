import json

import numpy as np
import pandas as pd
import pytest

from experiments.online_comparisons import replay as run


def test_reproduction():
    summary, early = run.replay()
    for data, name in [(summary, "summary.csv"), (early, "early.csv")]:
        pd.testing.assert_frame_equal(data, pd.read_csv(run.HERE / name), rtol=0, atol=6e-11)
    assert (len(summary), summary.rows.sum()) == (11, 68119)
    xjtu = summary.loc[summary.unit.str.startswith("XJTU-")]
    assert (len(xjtu), xjtu.cells.sum(), xjtu.rows.sum()) == (6, 13, 5587)
    np.testing.assert_allclose(
        xjtu[["base_rmse_pp", "filtered_rmse_pp", "extended_rmse_pp"]].mean(),
        [0.768053, 0.742999, 0.813343], rtol=0, atol=5e-7,
    )
    assert (len(early), early.cells.sum(), early.rows.sum()) == (3, 7, 1872)
    np.testing.assert_allclose(
        early[["eta_q_rmse_pp", "corrected_rmse_pp"]].mean(), [0.382612, 0.122882], rtol=0, atol=5e-7,
    )


@pytest.mark.parametrize("kind", ["identity", "ema3", "trend9"])
def test_online_prefix_and_cell_reset(kind):
    x = pd.Series([1., 2., 4., 8., 16., 32.])
    ids = pd.Series(["a", "b", "a", "b", "a", "b"])
    both = run.smooth(x, ids, kind)
    pd.testing.assert_series_equal(both[:4], run.smooth(x[:4], ids[:4], kind))
    for cell in ["a", "b"]:
        mask = ids == cell
        pd.testing.assert_series_equal(both[mask], run.smooth(x[mask], ids[mask], kind))


def test_cell_weighting():
    cell = pd.Series(["a", "a", "b"])
    stats = run.errors(cell, pd.Series([1., 1., 0.5]), pd.Series([1., 1., 0.6]))
    np.testing.assert_allclose(run.metrics(stats), [5., 10.])


def test_locked_components():
    plans = json.loads((run.HERE / "lock.json").read_text())
    for plan in plans["groups"].values():
        assert plan["seeds"] == list(range(5))
        for model in ["base", "filtered", "extended"]:
            if model not in plan:
                continue
            weights = plan[model]["weights"]
            assert 0 < min(weights.values()) and max(weights.values()) <= 1
            assert sum(weights.values()) == pytest.approx(1)
            if model != "base":
                assert set(weights) == set(plan[model]["filters"])
