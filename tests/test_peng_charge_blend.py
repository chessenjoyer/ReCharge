import numpy as np
import pandas as pd
import pytest

from soh.peng.charge_blend import select_weights
from soh.peng.ensemble import component_count
from benchmarks.peng_cnn_blend import add_cnn, choose


def oof(errors, cell_sizes):
    rows = [(f"cell-{cell}", row) for cell, size in enumerate(cell_sizes) for row in range(size)]
    index = pd.MultiIndex.from_tuples(rows, names=["cell", "original_row"])
    return pd.DataFrame({name: .8 + value for name, value in errors.items()}, index=index).assign(target=.8)


def test_paired_networks_can_cancel_errors_and_weights_ignore_column_order():
    frame = oof({"cnn_transformer": .03, "cnn_cbam_transformer": -.02}, [7, 11, 6])
    expected = {"cnn_transformer": .4, "cnn_cbam_transformer": .6}
    assert select_weights(frame) == expected
    assert select_weights(frame.iloc[::-1, ::-1]) == expected
    assert select_weights(frame.assign(old_head=.8)) == {"old_head": 1.0}


def test_gives_each_cell_equal_weight_and_rejects_duplicate_validation_rows():
    # One 40-cycle cell favors A; each of the other two cells favors B.
    frame = oof({"a": np.r_[np.zeros(40), .1, .1],
                 "b": np.r_[np.full(40, .1), 0., 0.]}, [40, 1, 1])
    assert select_weights(frame) == {"b": 1.0}
    with pytest.raises(ValueError, match="unique validation rows"):
        select_weights(pd.concat([frame, frame.iloc[:1]]))


def test_limits_the_number_of_separate_heads_and_preserves_whole_percent():
    rng = np.random.default_rng(2026)
    frame = oof({str(i): rng.normal(0, .03, 360) for i in range(8)}, [120, 120, 120])
    selected = select_weights(frame)
    units = np.array(list(selected.values())) * 100
    assert 1 <= len(selected) <= 5 and (units > 0).all()
    np.testing.assert_allclose(units, np.round(units), atol=1e-12)
    assert round(units.sum()) == 100


def test_counts_both_tabm_heads_in_the_five_model_budget():
    # Independent columns would all enter the unconstrained optimum. Give TabM
    # lower variance so it stays after the more expensive model count is applied.
    rng = np.random.default_rng(42)
    names = ["tabm_history", "cnn_transformer", "cnn_cbam_transformer", "ridge", "catboost"]
    frame = oof({name: rng.normal(0, .01 if name == "tabm_history" else .05, 480)
                 for name in names}, [120]*4)
    selected = select_weights(frame)
    assert "tabm_history" in selected
    assert component_count(selected) <= 5 and len(selected) <= 4


def test_oversize_incumbent_cannot_be_selected_even_with_smaller_error():
    # Six distinct base predictors, including a fitted age reference.
    old = ["a", "b", "c", "d", "e", "age_reference"]
    rng = np.random.default_rng(42)
    frame = oof({name: rng.normal(0, .03, 30) for name in old}, [10]*3)
    frame["cnn_transformer"] = frame["a"]
    frame["cnn_cbam_transformer"] = frame["b"]
    recipe = dict(weights={k: 1/6 for k in old}, model_count=6, postprocessing={"holt_span": 1})
    plans, audit = choose(frame, frame.target.to_numpy() + 1e-8, recipe)
    assert audit[0]["allowed"] is False
    for plan in plans.values():
        assert plan["kind"] == "blend" and component_count(plan["weights"]) <= 5


def test_forecast_zip_is_matched_by_source_row_and_cell(tmp_path):
    frame = oof({"a": np.array([.01, .02])}, [2])
    path = tmp_path / "fold_0.npz"
    np.savez(path, cell=["cell-0"]*2, original_row=[1, 0], target=[.8, .8],
             cnn_transformer=[.7, .9], cnn_cbam_transformer=[.6, .8])
    joined = add_cnn(frame, [path], [["cell-0"]])
    np.testing.assert_array_equal(joined.cnn_transformer, [.9, .7])
    with pytest.raises(ValueError, match="roster"):
        add_cnn(frame, [path], [["different-battery"]])
