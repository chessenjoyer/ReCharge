import numpy as np
import pandas as pd
import pytest
import torch

from experiments.cs2_benchmark import design, physical


def rows(cell):
    index = pd.MultiIndex.from_product([[cell], [0, 1, 3, 4, 5]], names=design.KEY)
    return pd.DataFrame(np.arange(5 * 72).reshape(5, 72).astype(float), index=index,
                        columns=[f"f{i}" for i in range(71)] + ["age"])


def test_adjacent_cs2_pairs_and_train_only_scale():
    train = pd.concat([rows("a"), rows("b")])
    query = rows("c")
    x, left, q = physical.training_arrays(train, query)
    np.testing.assert_array_equal(left, [0, 2, 3, 5, 7, 8])
    np.testing.assert_array_equal(left, design.pair_indices(train.index)[::2])
    query.iloc[-1] = 100000
    x2, _, q2 = physical.training_arrays(train, query)
    np.testing.assert_array_equal(x, x2)
    np.testing.assert_array_equal(q[:-1], q2[:-1])
    np.testing.assert_array_equal(q2[-1], 1)


def test_reject_invalid_roles_and_ages():
    with pytest.raises(ValueError, match="Overlapping"):
        physical.training_arrays(rows("a"), rows("a"))
    with pytest.raises(ValueError, match="order"):
        physical.training_arrays(rows("a").iloc[::-1], rows("c"))
    with pytest.raises(ValueError, match="features"):
        physical.training_arrays(rows("a").rename(columns={"age": "target"}), rows("c"))
    with pytest.raises(ValueError, match="batch"):
        physical.fit("liu", None, rows("a"), np.ones(5), rows("b"), 42, [1])


@pytest.mark.parametrize("size", [1024, 1025, 1350, 2048])
def test_padding_has_zero_weight_and_preserves_every_pair(size):
    order = torch.arange(size) * 2
    valid = []
    for endpoints, mask in physical.batches(order):
        assert len(mask) == physical.BATCH and mask.dtype == torch.bool
        first, second = endpoints.chunk(2)
        assert len(first) == physical.BATCH and mask.any()
        torch.testing.assert_close(second, first + 1)
        valid.append(first[mask])
    torch.testing.assert_close(torch.cat(valid), order)


def test_reject_changed_source(tmp_path):
    source = tmp_path / "wang_pinn4soh_full" / "Model"
    source.mkdir(parents=True)
    (source / "Model.py").write_text("raise RuntimeError('should not execute')", encoding="utf-8")
    with pytest.raises(ValueError, match="Unrecognized"):
        physical.source_root(tmp_path, "wang")
