import numpy as np
import pandas as pd
import pytest
import torch

from experiments.xjtu_paper26.models import MODELS, MultiHeadSE
from experiments.xjtu_paper26.run import WINDOW, arrays, check
from experiments.xjtu_paper26.score import RESULTS, compare


def frame(cells):
    index = pd.MultiIndex.from_product([cells, range(1, 16)], names=["cell", "original_row"])
    return pd.DataFrame({"x": np.arange(len(index), dtype=float)}, index=index)


def test_no_cross_cell_history_or_query_dependent_scaling():
    train = frame(["train"])
    query = frame(["one", "two"])
    first, normal = arrays(train, query)
    query.iloc[10:15] = 9000
    second, changed = arrays(train, query)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(normal[:10], changed[:10])
    np.testing.assert_array_equal(normal[15:], changed[15:])
    np.testing.assert_array_equal(normal[15, :, 0], np.repeat(normal[15, -1, 0], WINDOW))
    assert normal[15, -1, 0] == pytest.approx((15 - 7) / train.x.std(ddof=0))
    assert not np.array_equal(normal[10], changed[10])


def test_reject_overlap_and_nonchronological_data():
    train = frame(["train"])
    with pytest.raises(ValueError, match="overlap"):
        arrays(train, train)
    with pytest.raises(ValueError, match="ordered"):
        arrays(train, frame(["test"]).iloc[::-1])


@pytest.mark.parametrize("name", list(MODELS))
def test_no_cross_query_attention(name):
    model = MODELS[name](92).eval()
    x = torch.randn(4, WINDOW, 92)
    with torch.inference_mode():
        pred = model(x)
        assert pred.shape == (4,)
        torch.testing.assert_close(pred[2:3], model(x[2:3]), rtol=2e-5, atol=1e-6)


def test_independent_head_mean_matches_equations():
    block = MultiHeadSE()
    x = torch.randn(3, 5, 128)
    expected = torch.stack([x * head(x.mean(1))[:, None, :] for head in block.heads]).mean(0)
    torch.testing.assert_close(block(x), expected)
    assert len({head[0].weight.data_ptr() for head in block.heads}) == 4


@pytest.mark.parametrize("name", list(MODELS))
def test_frozen_epoch_selected_on_validation(name):
    folder = RESULTS / name
    plan = check(name, folder)
    curve = pd.read_csv(folder / "epochs.csv")
    assert plan["validation"]["epoch"] == curve.loc[curve.rmse_pp.idxmin(), "epoch"]
    assert sorted(pd.Series(plan["folds"]).value_counts()) == [14, 14, 14]
    assert not set(plan["folds"]).intersection(plan["test_cells"])
    assert len(plan["features"]) == 92
    assert plan["params"] == sum(p.numel() for p in MODELS[name](92).parameters())


def test_replay_both_metrics_and_paired_intervals():
    compare(RESULTS, replay=True)
