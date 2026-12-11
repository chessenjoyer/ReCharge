import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from experiments.xjtu_local.blend import BOOST, NET, weights
from experiments.xjtu_local.experiment import MATCHED, OUT, VIEWS, choose, design
from soh.peng.data import Cell


@pytest.mark.parametrize("view", VIEWS)
def test_independent_of_future(view):
    x = np.random.default_rng(42).uniform(.05, 2., (60, 16))
    cell = Cell("synthetic", None, x, np.arange(60) * 2)
    full = design([cell], view)
    for end in (1, 7, 12, 19, 34, 50):
        prefix = replace(cell, X=x[:end], rows=cell.rows[:end])
        for observed, expected in zip(design([prefix], view), full, strict=True):
            np.testing.assert_array_equal(observed, expected[:end])


def test_label_hashes_and_selection():
    reference = pd.read_csv(MATCHED / "contexts.csv")
    actual = pd.read_csv(OUT / "contexts.csv", dtype={"fold": str})
    assert len(actual) == 18
    pd.testing.assert_frame_equal(actual, reference[reference.fold != "refit"].reset_index(drop=True))
    plan = json.loads((OUT / "plan.json").read_bytes())
    assert choose(pd.read_csv(OUT / "trials.csv")) == plan["selected"]


def test_weights_minimize_joint_criterion_on_grid():
    a, b, c = np.eye(3)
    y = .17 * a + .31 * b + .52 * c
    inputs = pd.DataFrame({NET: a, BOOST: b, "prediction": c, "target": y})
    assert weights(inputs) == dict(curve=.17, catboost=.31, extra=.52)


def test_validation_improvement_stays_on_development():
    scores = pd.read_csv(OUT / "validation_metrics.csv")
    criterion = scores.rmse_pp + scores.mape_pct
    pair = criterion[scores.model == "pair"].to_numpy()
    triple = criterion[scores.model == "blend"].to_numpy()
    assert len(pair) == len(triple) == 6
    assert (triple <= pair + 1e-10).all()


def test_synthetic_replay(monkeypatch, tmp_path):
    from experiments.xjtu_local import blend

    frames, targets = [], []
    for group in blend.GROUPS:
        index = pd.MultiIndex.from_product([[group], ["a", "b"], [0, 1]], names=blend.KEY)
        targets.append(pd.Series(.95, index=index))
        for seed in range(5):
            estimate = pd.DataFrame(dict(curve=.94, catboost=.96, extra=.95,
                                         pair=.93, blend=.95), index=index)
            frames.append((group, seed, estimate))
    monkeypatch.setattr(blend, "forecasts", lambda *_: frames)
    monkeypatch.setattr(blend, "paired", lambda _: pd.concat(targets).to_frame("target"))
    blend.evaluate(tmp_path, {}, {})
    summary = pd.read_csv(tmp_path / "comparison.csv", index_col=0)
    assert summary.loc["macro", "pair_rmse_pp"] == pytest.approx(2)
    assert summary.loc["macro", "blend_rmse_pp"] == 0
    intervals = pd.read_csv(tmp_path / "intervals.csv")
    delta = intervals.query("reference == 'pair' and metric == 'rmse_pp'").delta
    assert delta.item() == pytest.approx(-2)
