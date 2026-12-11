import pytest

from soh.release import check_release
from soh.release.check_documents import check_local_links
from soh.release.check_ncm import _validation_winner


def test_reference_must_match_source_experiment():
    rows = check_release.read_final()
    rows[0]["new_rmse"] = str(float(rows[0]["new_rmse"]) + 0.1)
    with pytest.raises(ValueError, match="rmse differs from source experiment"):
        check_release.check_comparison(rows)


def test_ncm_balances_both_metrics_and_checks_the_weights():
    plan = {
        "validation": {
            "best_rmse": {"rmse": 1.0, "mape": 1.8},
            "best_mape": {"rmse": 1.5, "mape": 1.0},
            "balanced": {"rmse": 1.1, "mape": 1.2},
        },
        "weights": {"balanced": 1.0},
    }
    assert _validation_winner(plan, "online") == "balanced"
    plan["weights"] = {"unknown": 1.0}
    with pytest.raises(ValueError, match="blend weights invalid"):
        _validation_winner(plan, "online")


def test_local_links_ignore_anchors_and_external_urls(tmp_path):
    source = tmp_path / "README.md"
    source.write_text("[header](#top) [paper](https://example.org) [table](scores.csv#ref)", encoding="utf-8")
    with pytest.raises(ValueError, match="missing scores.csv"):
        check_local_links(tmp_path)
    (tmp_path / "scores.csv").touch()
    assert check_local_links(tmp_path) == 1
