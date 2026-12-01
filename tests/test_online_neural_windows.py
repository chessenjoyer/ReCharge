import numpy as np
import pytest
import torch

from benchmarks.peng_capacity_plateau import closest_width, parameter_count
from benchmarks.peng_sequence_capacity import SequenceRegressor, trailing_windows


def test_window_uses_only_same_cell_prefix():
    ids = np.repeat(["a", "b"], [12, 4])
    values = np.arange(len(ids))[:, None]
    windows = trailing_windows(values, ids)[:, :, 0]
    np.testing.assert_array_equal(windows[11], np.arange(2, 12))
    assert (windows[12] == 12).all()
    for t, indices in enumerate(windows):
        assert np.all(indices <= t) and np.all(ids[indices] == ids[t])
        prefix = trailing_windows(values[:t+1], ids[:t+1])
        np.testing.assert_array_equal(prefix[-1, :, 0], indices)


@pytest.mark.parametrize("features", [8, 17])
@pytest.mark.parametrize("family", ["lstm", "gru", "transformer"])
def test_sequence_parameter_budget_matches_trainable_weights(family, features):
    width = closest_width(family, 40_000, features)
    model = SequenceRegressor(family, features, width)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert count == parameter_count(family, width, features)
    with torch.inference_mode():
        assert model(torch.zeros(2, 10, features)).shape == (2,)
