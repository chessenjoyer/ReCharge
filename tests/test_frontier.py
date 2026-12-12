import numpy as np
import pandas as pd
import pytest

from soh.online.charge import measurements
from soh.online.features import SIGNALS, charge_history
from soh.online.selection import combine, metrics, select


def test_discharge_samples_are_outside_charge_boundary():
    record = {
        "relative_time_min": [0., 1., 2., 0., 1.],
        "current_A": [1., 1., .2, -2., -2.],
        "temperature_C": [23., 24., 26., 28., 26.],
        "voltage_V": [3., 3.8, 4.2, 4., 3.5],
    }
    before = measurements(record)
    assert before["q"] == pytest.approx((60 + 36) / 7200)
    for name in ("current_A", "temperature_C", "voltage_V"):
        record[name][-2:] = [900., 800.]
    assert before == measurements(record)


def test_past_features_unchanged_when_future_or_capacity_is_replaced():
    rng = np.random.default_rng(42)
    raw = pd.DataFrame(rng.random((58, len(SIGNALS))), columns=SIGNALS)
    raw["capacity"] = rng.normal(size=len(raw))
    raw["group"] = "batch"
    expected = charge_history(raw)
    assert {"capacity", "cell", "group", "target"}.isdisjoint(expected)
    for n in (1, 5, 6, 11, 24, 42):
        future = raw.copy()
        future.loc[n:, SIGNALS] = .123
        future["capacity"] = -1.e3
        pd.testing.assert_frame_equal(expected.iloc[:n], charge_history(future).iloc[:n])
        pd.testing.assert_frame_equal(expected.iloc[:n], charge_history(raw.iloc[:n]))


def test_cell_macro_is_not_dominated_by_long_cells():
    y = np.ones(10)
    r = metrics(np.r_[.1, np.zeros(9)], y, np.array(["A"] + ["B"]*9))
    assert r == pytest.approx(dict(rmse_pp=5., mape_pct=5.))


def test_grid_selects_a_convex_combination_and_only_one_network_checkpoint():
    oof = pd.DataFrame(dict(balance_60=[.96, .96], balance_120=[.5, .5],
                            correction=[1.04, 1.04], tree=[1.2, .8]),
                       index=pd.Index(["a", "b"], name="cell"))
    plan = select(oof, np.ones(2))
    assert plan["network"] == "balance_60"
    assert plan["weights"] == {"balance_60": .5, "correction": .5}
    with pytest.raises(ValueError):
        combine(oof, {"correction": -1., "tree": 2.})


def test_published_replay_verifies_inputs_and_scores(tmp_path):
    from recharge.frontier import replay, trial

    replay(tmp_path)
    assert pd.read_csv(tmp_path / "cells.csv").shape[0] == 13 * 5
    with pytest.raises(ValueError, match="separate"):
        replay(trial.RESULTS)


def test_validation_rejects_replaced_weights(tmp_path):
    import json
    from shutil import copyfile
    from experiments.xjtu_frontier import run_charge as trial

    plan = json.loads((trial.RESULTS / "plan.json").read_bytes())
    plan["weights"] = {plan["network"]: 1.0}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    copyfile(trial.RESULTS / "validation.csv.gz", tmp_path / "validation.csv.gz")
    with pytest.raises(ValueError, match="weights"):
        trial.check_plan(tmp_path)
