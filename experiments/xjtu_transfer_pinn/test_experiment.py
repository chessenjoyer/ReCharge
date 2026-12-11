import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from experiments.xjtu_transfer_pinn.experiment import GROUPS, OUT, features, selection_plan
from soh.peng.data import Cell


def example():
    fields = ["CC Q", "CV Q", "CC charge time", "voltage mean"]
    api = SimpleNamespace(data=SimpleNamespace(FEATURE_COLS=fields))
    protocol = SimpleNamespace(group_of={"cell": GROUPS[2]}, api=api)
    values = np.random.default_rng(42).uniform(.1, 3., size=(20, len(fields)))
    rows = np.arange(20) * 2 + 5
    return protocol, Cell("cell", Path("unused.csv"), values, rows)


@pytest.mark.parametrize("cut", [1, 4, 8, 15])
@pytest.mark.parametrize("blind", [True, False])
def test_charge_features_do_not_change_with_future_observations(cut, blind):
    protocol, cell = example()
    prefix = replace(cell, X=cell.X[:cut], rows=cell.rows[:cut])
    expected = features(protocol, prefix, blind)
    np.testing.assert_array_equal(features(protocol, cell, blind)[:cut], expected)
    cell.X[cut:] *= 100
    np.testing.assert_array_equal(features(protocol, cell, blind)[:cut], expected)


def test_blind_features_need_no_regime_lookup():
    protocol, cell = example()
    tagged = features(protocol, cell)
    protocol.group_of.clear()
    blind = features(protocol, cell, blind=True)
    tag = slice(-len(GROUPS) - 1, -1)
    assert np.all(tagged[:, tag].sum(axis=1) == 1)
    assert not blind[:, tag].any()
    tagged[:, tag] = 0.
    np.testing.assert_array_equal(blind, tagged)


@pytest.mark.parametrize("blind", [True, False])
def test_frozen_recipe_matches_validation_grid(blind):
    output = OUT.with_name("blind") if blind else OUT
    plan = json.loads((output / "selection.json").read_bytes())
    protocol = SimpleNamespace(manifest=lambda: plan["roster"])
    trials = pd.read_csv(output / "trials.csv")
    assert selection_plan(protocol, trials, blind) == plan
    with pytest.raises(ValueError, match="validation grid"):
        selection_plan(protocol, trials.iloc[1:], blind)
