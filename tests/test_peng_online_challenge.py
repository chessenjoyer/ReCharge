from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from benchmarks.peng_online_challenge import KEY, align, ema, features, mixture, segments_for, smoothed


def test_history_and_filter_are_causal_and_restart_at_cell_boundary():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 16))
    def cell(array):
        return SimpleNamespace(X=array, rows=np.arange(len(array)))

    np.testing.assert_allclose(features([cell(x)], "history")[:31], features([cell(x[:31])], "history"))
    ids = np.repeat(["a", "b"], 40)
    rows = np.tile(np.arange(40), 2)
    filtered = smoothed(x[:, 0], segments_for(ids, rows), 15)
    for start in (0, 40):
        prefix = x[start:start+17, 0]
        first = ema(prefix, 15)
        np.testing.assert_allclose(filtered[start:start+17], first + .5*(first-ema(first, 15)))


def test_model_budget_counts_tabm_heads_and_alignment_rejects_extra_keys():
    w = mixture({"tabm_raw":.4, "a":.35, "b":.2, "c":.05}, "new", .35)
    assert set(w) == {"tabm_raw", "a", "b", "new"}
    assert sum(w.values()) == pytest.approx(1.)
    df = pd.DataFrame({"cell":["a","a"],"original_row":[0,1],"target":[1.,.9]})
    with pytest.raises(ValueError, match="keys"):
        align(df, df.iloc[:1].set_index(KEY).index, np.ones(1))
