"""Regression tests for the nested CS2 comparison."""
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from .compare import (FROZEN, MODELS, POOLS, aggregate, apply, choose, errors)
from .design import CELLS, COMPONENTS, EPOCHS, KEY, SEEDS, outer, pair_indices, split
from .forecasts import CONTROLS, NEURAL
from .train import epoch_for, inner
from .diagnostics import gap_stats


def signal(cells=CELLS):
    index = pd.MultiIndex.from_product([cells, [0, 1, 3]], names=KEY)
    return pd.Series(np.linspace(1., .8, len(index)), index=index)


def test_oof_excludes_both_cells_and_aligns_labels():
    parts = {p: signal(p).to_frame("pred") for p in combinations(CELLS, 2)}
    for held in CELLS:
        y = signal(outer(held))
        oof = inner(parts, held, y)
        assert oof.index.equals(y.index)
        for c in outer(held):
            pd.testing.assert_frame_equal(oof.loc[c], parts[tuple(sorted([held,c]))].loc[c])
        with pytest.raises(ValueError):
            inner(parts, held, signal())


def test_no_crossing_missing_rows_and_cell_boundaries():
    y = signal()
    x = y.to_frame("voltage")
    held = CELLS[0]
    train, labels, query = split(x, y, outer(held), [held])
    np.testing.assert_array_equal(pair_indices(train.index), [0, 1, 3, 4, 6, 7])
    changed = y.copy()
    changed.loc[held] = 100
    np.testing.assert_array_equal(split(x, changed, outer(held), [held])[1], labels)
    assert set(query.index.get_level_values("cell")) == {held}


def test_epochs_and_blends_use_only_inner_predictions():
    held = CELLS[0]
    y = signal(outer(held))
    epochs = pd.DataFrame({e: y + (e-40)*.001 for e in EPOCHS})
    assert epoch_for(epochs, y) == 40
    names = (*COMPONENTS, *CONTROLS, *NEURAL, "zhang130", *POOLS["recharge_pairs"])
    valid = pd.DataFrame({m: y + .02 for m in names})
    valid["balance_rmse"] = y - .02
    valid["balance_120"] = y + .005
    weights = choose(held, valid, y)
    assert weights["xjtu_fixed"] == FROZEN
    assert weights["best_single"] == {"balance_120": 1.}
    assert weights["balance_selected"] == {"balance_120": 1.}
    for model, w in weights.items():
        assert len(w) <= 3 and sum(w.values()) == pytest.approx(1)
        assert all(v > 0 and round(v, 2) == v for v in w.values())
        if model in POOLS:
            assert set(w).issubset(POOLS[model])
    assert errors(apply(valid, weights).expanded, y)["rmse_pp"] < 1e-8
    with pytest.raises(ValueError):
        choose(CELLS[1], valid, y)
    with pytest.raises(ValueError):
        choose(held, valid.iloc[::-1], y)


def test_macro_cell_first_then_seed_median():
    val, test = [], []
    for model in MODELS:
        for i, held in enumerate(CELLS):
            val.append(dict(held=held, model=model, rmse_pp=i, mape_pct=1.))
            for seed in SEEDS:
                err = 40 if seed == i else 0
                test.append(dict(held=held, seed=seed, model=model, rows=[880,970,1036,1025][i],
                                 rmse_pp=err, mape_pct=err/2))
    dev, scores = pd.DataFrame(val), pd.DataFrame(test)
    out = aggregate(dev, scores)
    assert out["summary"].test_rmse_pp.eq(10).all()
    assert out["summary"].test_mape_pct.eq(5).all()
    assert out["by_cell"].rmse_pp.eq(0).all()
    with pytest.raises(ValueError):
        aggregate(dev, scores.iloc[:-1])


def test_common_methods_are_reported():
    from .design import ROOT
    previous = pd.read_csv(ROOT.parent / "benchmark26/results/summary.csv")
    assert set(previous.model).issubset(MODELS)


def test_post_gap_diagnostic_keeps_every_reference():
    y = signal(CELLS[:1])
    stats = gap_stats(y + [0., .03, -.04], y)
    assert stats["rows"] == 3 and stats["after_gap"] == 1
    assert stats["squared_error_pct"] == pytest.approx(64.)
    assert stats["peak_after_gap"]
