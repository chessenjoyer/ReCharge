import pytest
from recharge_baseline.soh_metrics import metrics


def test_soh_metric_units():
    result = metrics([100, 50], [90, 55])
    assert result['mae_pp'] == pytest.approx(7.5)
    assert result['mape_pct'] == pytest.approx(10)
    assert result['rmse_pp'] == pytest.approx(62.5 ** .5)


def test_zero_target_rejected():
    with pytest.raises(ValueError):
        metrics([0], [1])
