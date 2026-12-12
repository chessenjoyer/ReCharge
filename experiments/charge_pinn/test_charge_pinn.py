import numpy as np
import pandas as pd
import pytest

from experiments.charge_pinn.run import ref, training_arrays


def samples():
    index = pd.MultiIndex.from_tuples(
        [("A", 0), ("A", 1), ("A", 3), ("B", 0), ("B", 1), ("B", 2)], names=ref.KEY,
    )
    train = pd.DataFrame({"q": np.arange(6.), "age": np.arange(6.)}, index=index)
    test = pd.DataFrame({"q": [2.5, 1.e6], "age": [0., 1.]},
                        index=pd.MultiIndex.from_tuples([("C", 0), ("C", 1)], names=ref.KEY))
    mapping = pd.DataFrame({"raw": [0, 1, 2, 3, 5, 6]}, index=index)
    return train, test, mapping


def test_pairs_never_cross_cell_csv_or_raw_gaps(monkeypatch):
    train, query, mapping = samples()
    monkeypatch.setattr(ref, "load_table", lambda path: mapping)
    _, left, _ = training_arrays(train, query)
    np.testing.assert_array_equal(left, [0, 4])


def test_query_cannot_set_scale(monkeypatch):
    train, query, mapping = samples()
    monkeypatch.setattr(ref, "load_table", lambda path: mapping)
    x, _, q = training_arrays(train, query)
    x_short, _, q_short = training_arrays(train, query.iloc[:1])
    np.testing.assert_array_equal(x, x_short)
    np.testing.assert_array_equal(q[:1], q_short)
    np.testing.assert_allclose(q[:, 0], [0., 1.])
    np.testing.assert_allclose(x[:, 0], np.linspace(-1, 1, len(x)))


def test_reject_overlapping_cells_and_misplaced_age():
    train, query, _ = samples()
    with pytest.raises(ValueError, match="Overlapping"):
        training_arrays(train, train.iloc[:1])
    with pytest.raises(ValueError, match="coordinate"):
        training_arrays(train[["age", "q"]], query[["age", "q"]])
