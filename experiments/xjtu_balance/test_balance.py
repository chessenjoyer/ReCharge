import numpy as np
import pandas as pd
import pytest

from experiments.xjtu_balance import compare
from experiments.xjtu_balance.kernel import history
from experiments.xjtu_balance.observer import observer
from experiments.xjtu_balance.signals import INDEX, design, paired_rows


def test_record_link_uses_first_match_and_never_looks_ahead():
    signals = np.arange(6 * 16).reshape(6, 16)
    signatures = signals[:, INDEX]
    keys = np.concatenate([signatures, signatures])
    assert list(paired_rows(signals, keys)) == list(range(6))
    with pytest.raises(ValueError, match="signature"):
        list(paired_rows(signals, keys[:4]))


@pytest.mark.parametrize("cut", [1, 2, 7, 8, 9, 15, 31, 32, 63])
def test_design_is_invariant_to_future_charges(cut):
    rng = np.random.default_rng(42)
    valid = np.ones(64, dtype=bool)
    valid[[0, 7, 12, 31]] = False
    arrays = [rng.random((64, 16)), np.arange(64), rng.random((64, 37)),
              rng.random(64) + 1, valid]
    x = design(*arrays)
    short = design(*(a[:cut] for a in arrays))
    assert np.isfinite(x).all()
    np.testing.assert_allclose(x[:cut], short, atol=1e-12, rtol=0)
    np.testing.assert_allclose(history(x)[:cut], history(short), atol=1e-12, rtol=0)
    np.testing.assert_allclose(observer(x)[:cut], observer(short), atol=1e-12, rtol=0)


def test_weights_use_percentage_points():
    idx = pd.MultiIndex.from_product([compare.GROUPS, ["a", "b"], [0, 1]], names=["group", "cell", "row"])
    target = pd.Series(.90, index=idx)
    table = pd.DataFrame(dict(low=.85, high=.95), index=idx)
    weights, scores = compare.optimize(target, table, ("low", "high"))
    assert weights == {"low": 50, "high": 50}
    np.testing.assert_allclose(scores, 0, atol=1e-10)


def test_validation_never_reads_test_files(monkeypatch):
    original = compare.load

    def validation_only(path):
        assert "validation" in path.name
        return original(path)

    monkeypatch.setattr(compare, "load", validation_only)
    df = compare.predictions(True)
    assert len(df) == 17559
    assert df.index.get_level_values("cell").nunique() == 42


def test_changed_weights_block_test(monkeypatch, tmp_path):
    monkeypatch.setattr(compare, "select", lambda frame: ({"ok": True, "shape": {}}, None))
    monkeypatch.setattr(compare, "predictions", lambda validation: None)
    (tmp_path / "weights.json").write_text("{}")
    with pytest.raises(ValueError, match="weights"):
        compare.replay("score", tmp_path)
