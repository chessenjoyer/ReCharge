from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from experiments.xjtu_frontier.stack import estimate, fit_weights
from experiments.xjtu_stream.model import AgeingCurve, Stream, features, scale, transform
from experiments.xjtu_stream.run import infer
from experiments.xjtu_pooled.protocol import KEY


def sample(seed=4):
    return SimpleNamespace(rows=np.arange(5, 65, 2), X=np.random.default_rng(seed).uniform(.05, 2, (30, 16)))


@pytest.mark.parametrize("cut", [1, 7, 8, 9, 20, 29])
def test_future_and_capacity_are_inaccessible(cut):
    cell = sample()
    full = features(cell, None)
    cell.X[cut:] = 9999
    cell.capacity = np.full(len(cell.X), -1)
    np.testing.assert_array_equal(features(cell, None)[:cut], full[:cut])
    np.testing.assert_array_equal(full[:, 54:60], 0)
    prefix = SimpleNamespace(rows=cell.rows[:cut], X=cell.X[:cut])
    np.testing.assert_array_equal(features(prefix, None), full[:cut])


def test_row_inference_matches_training_architecture():
    train = features(sample(), "XJTU-RW")
    query = features(sample(9), "XJTU-RW")
    x = transform(query, scale(train))
    networks = [AgeingCurve(x.shape[1], .1) for _ in range(4)]
    states = [model.state_dict() for model in networks]
    layers = [(np.stack([m[f"encoder.{i}.weight"].numpy() for m in states]),
               np.stack([m[f"encoder.{i}.bias"].numpy() for m in states])) for i in (0, 2, 4)]
    with torch.no_grad():
        batched = torch.stack([model(torch.tensor(x, dtype=torch.float32)) for model in networks]).mean(0)
    np.testing.assert_allclose([infer(row, layers) for row in x], batched, rtol=0, atol=3e-7)


def test_age_and_schema_must_be_known_at_prediction_time():
    stream = Stream()
    stream.observe(4, np.ones(16))
    with pytest.raises(ValueError, match="chronological"):
        stream.observe(4, np.ones(16))
    with pytest.raises(ValueError, match="16 finite"):
        stream.observe(5, np.ones(17))


def test_two_scale_blend_never_uses_a_later_observation():
    index = pd.MultiIndex.from_product([["a", "b"], ["cell1", "cell2"], range(15)], names=KEY)
    names = list("abcdef")
    frame = pd.DataFrame(np.random.default_rng(42).uniform(.8, 1, (60, 7)),
                         index=index, columns=names + ["target"])
    plan = fit_weights(frame, names, 5)
    assert len(set(plan["level"]) | set(plan["detail"])) <= 5
    past = estimate(frame, plan)[:27]
    frame.iloc[27:, :] = 999
    frame.pop("target")
    pd.testing.assert_series_equal(estimate(frame, plan)[:27], past)
    pd.testing.assert_series_equal(estimate(frame.iloc[:27], plan), past)
