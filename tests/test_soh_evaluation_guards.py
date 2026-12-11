import numpy as np
import pandas as pd
import pytest

from soh.metrics import pooled_scores, summarize
from soh.peng.evaluation import paired_intervals, predict_fixed_batches


def test_pooled_scores_reject_permuted_battery_cycle_keys():
    keys = pd.MultiIndex.from_tuples([("A", 0), ("B", 0)])
    target = pd.Series([.9, .8], index=keys)
    with pytest.raises(ValueError, match="different row indices"):
        pooled_scores(target, target.iloc[::-1])
    assert pooled_scores(target, target.copy()) == (0., 0.)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, 0., -.2])
def test_invalid_label_cannot_remove_a_battery_from_scoring(invalid):
    target = [.9, invalid]
    with pytest.raises(ValueError, match="finite positive"):
        summarize(["A", "B"], target, [.9, .7])
    with pytest.raises(ValueError, match="finite positive"):
        pooled_scores(target, [.9, .7])


def test_neighbor_effect_in_second_block_triggers_isolated_predictions():
    class Estimator:
        def predict(self, batch):
            values = batch[:, 0]
            return values + (values.sum() - values) * (values >= 5)

    queries = np.arange(1., 9.)[:, None]
    filler = np.zeros((4, 1))
    forecasts, delta = predict_fixed_batches(Estimator(), queries, filler, audit=True)
    np.testing.assert_array_equal(forecasts, queries[:, 0])
    assert delta == 21.
    assert not filler.any()


def test_nonfinite_isolated_probe_cannot_pass_the_audit():
    class Estimator:
        def predict(self, batch):
            if np.count_nonzero(batch) == 1:
                return np.full(len(batch), np.nan)
            return batch[:, 0]

    with pytest.raises(ValueError, match="finite SoH prediction"):
        predict_fixed_batches(Estimator(), np.ones((3, 1)), np.zeros((4, 1)), audit=True)


def test_bootstrap_detects_entire_missing_model_seed():
    rows = pd.DataFrame([
        dict(unit="XJTU", cell=cell, model=model, seed=seed, rmse_pp=.5, mape_pct=.4)
        for cell in ("A", "B") for model, seed in (("base", 0), ("base", 1), ("new", 1))
    ])
    with pytest.raises(ValueError, match="Unpaired"):
        paired_intervals(rows, draws=20, models=["new"], reference="base")
