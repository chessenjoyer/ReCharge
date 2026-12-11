"""Protocol tests for the two online comparisons."""

import json

import pandas as pd
import pytest

from experiments.xjtu_stream import evaluate, matched


def test_select_does_not_open_test(monkeypatch, tmp_path):
    original = evaluate.load

    def validation_only(path):
        assert "validation" in path.name
        return original(path)

    monkeypatch.setattr(matched, "load", validation_only)
    monkeypatch.setattr(evaluate, "load", validation_only)
    evaluate.replay("select", tmp_path)
    matched.main("select", tmp_path)
    for name in ("postprocessing.json", "matched_plan.json"):
        assert json.loads((tmp_path / name).read_bytes()) == json.loads(
            (evaluate.ROOT / "results" / name).read_bytes()
        )


@pytest.mark.parametrize("stage", ["stream", "matched"])
def test_changed_plan_rejected_before_scoring(tmp_path, stage):
    for name in ("postprocessing.json", "matched_plan.json"):
        (tmp_path / name).write_text("{}")
    with pytest.raises(ValueError, match="validation"):
        (evaluate.replay if stage == "stream" else matched.main)("score", tmp_path)
    assert not list(tmp_path.glob("*.csv"))


def test_matched_comparison():
    table = matched.compare(matched.paired("test"), matched.choose(matched.paired("development")))
    expected = pd.read_csv(evaluate.ROOT / "results" / "matched.csv", index_col=0)
    pd.testing.assert_frame_equal(table, expected, atol=1e-10, rtol=0)
