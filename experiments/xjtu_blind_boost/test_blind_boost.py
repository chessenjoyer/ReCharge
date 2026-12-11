import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from experiments.xjtu_blind_boost.experiment import COLUMNS, OUT, VIEWS, choose, features, signals
from experiments.xjtu_pooled.protocol import GROUPS, KEY
from soh.metrics import pooled_scores
from soh.peng.data import Cell


@pytest.mark.parametrize("view", VIEWS)
def test_independent_of_identity_and_future(view):
    x = np.random.default_rng(42).uniform(.05, 2., (60, 16))
    cell = Cell("unit", None, x, np.arange(60) * 2)
    full = features(cell, view)
    for end in (1, 2, 7, 11, 12, 13, 35, 54):
        prefix = replace(cell, cell_id="other", X=x[:end], rows=cell.rows[:end])
        np.testing.assert_array_equal(features(prefix, view), full[:end])


def test_reject_capacity_or_unsorted_rows():
    x = np.ones((12, 17))
    with pytest.raises(ValueError):
        features(Cell("unit", None, x, np.arange(12)), "compact")
    with pytest.raises(ValueError):
        features(Cell("unit", None, x[:, :16], np.arange(12)[::-1]), "prefix")


def test_read_only_charge_inputs(monkeypatch, tmp_path):
    def read(path, usecols):
        assert len(usecols) == 16 and "capacity" not in usecols
        x = np.ones((3, 16))
        x[1, 3] = np.nan
        return pd.DataFrame(x, columns=COLUMNS)

    monkeypatch.setattr(pd, "read_csv", read)
    cell = signals(tmp_path / "synthetic.csv")
    assert cell.path is None
    np.testing.assert_array_equal(cell.rows, [0, 2])


def test_choose_uses_both_validation_metrics():
    rows = pd.DataFrame([("a", 4, 150, 1., .9), ("b", 6, 300, .9, 1.2)],
                        columns=["view", "depth", "trees", "rmse_pp", "mape_pct"])
    assert choose(rows) == {"view": "a", "depth": 4, "trees": 150}


def test_frozen_plan_and_validation_match():
    plan = json.loads((OUT / "plan.json").read_bytes())
    scores = pd.read_csv(OUT / "trials.csv")
    assert choose(scores) == plan["selected"]
    oof = pd.read_csv(OUT / "validation.csv.gz").set_index(KEY, verify_integrity=True)
    best = scores
    for key, value in plan["selected"].items():
        best = best[best[key] == value]
    best = best.set_index("group", verify_integrity=True)[["rmse_pp", "mape_pct"]]
    for group in GROUPS:
        part = oof.xs(group)
        expected = plan["roster"][group]["development"]
        assert set(part.index.unique("cell")) == set(expected)
        np.testing.assert_array_equal(part.fold, part.index.get_level_values("cell").map(expected))
        np.testing.assert_allclose(pooled_scores(part.target, part.prediction), best.loc[group],
                                   atol=1e-10, rtol=0)
