import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from experiments.xjtu_kernel.experiment import locked_parameters
from experiments.xjtu_kernel.model import features, predict


@pytest.mark.parametrize("cut", [1, 7, 8, 9, 15, 47])
def test_query_is_causal_and_does_not_depend_on_other_cells(cut):
    rng = np.random.default_rng(42)
    rows = np.arange(60) * 2
    x, query = rng.random((2, 60, 16))
    train = features(rows, x, 31)
    y = rng.uniform(.75, 1, len(train))

    def estimate(a):
        return next(predict(train, y, a, "log", [1.], [.01]))[-1]

    short = features(rows[:cut], query[:cut], 31)
    complete = features(rows, query, 31)
    np.testing.assert_array_equal(short, complete[:cut])
    np.testing.assert_allclose(estimate(short), estimate(np.vstack((complete, train)))[:cut],
                               rtol=0, atol=1e-12)


def test_wrong_dimensions_and_unsorted_rows_rejected():
    with pytest.raises(ValueError):
        features(np.arange(4), np.ones((4, 17)), 31)
    with pytest.raises(ValueError):
        features(np.array([1, 3, 2]), np.ones((3, 16)), 31)


def test_reject_plan_changed_after_validation(tmp_path):
    protocol = SimpleNamespace(manifest=lambda: {})
    plan = dict(span=31, view="log", width=1., penalty=.01)
    pd.DataFrame([dict(**plan, rmse_pp=1., mape_pct=.9)]).to_csv(tmp_path / "trials.csv", index=False)
    (tmp_path / "selection.json").write_text(json.dumps(dict(roster={}, parameters=plan)))
    assert locked_parameters(protocol, tmp_path) == plan
    plan["penalty"] = 1.
    (tmp_path / "selection.json").write_text(json.dumps(dict(roster={}, parameters=plan)))
    with pytest.raises(ValueError, match="validation"):
        locked_parameters(protocol, tmp_path)
