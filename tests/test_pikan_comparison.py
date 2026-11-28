import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('catboost')
from recharge_baseline.pikan_catboost import pair_indices, author_module
from recharge_baseline.pikan_sources import ROOT
from types import SimpleNamespace


def test_pairs_do_not_cross_battery_or_cycle_gap():
    frame = pd.DataFrame({'battery_id':['a','a','a','b','b'], 'cycle_index':[1,2,4,1,2]})
    left,right = pair_indices(frame)
    np.testing.assert_array_equal(left,[0,3])
    np.testing.assert_array_equal(right,[1,4])


def test_duplicate_cycle_is_rejected():
    with pytest.raises(ValueError):
        pair_indices(pd.DataFrame({'battery_id':['a','a'],'cycle_index':[1,1]}))


def test_catboost_weights_match_pair_endpoint_objective():
    frame = pd.DataFrame({'battery_id':['a']*4+['b']*3,'cycle_index':[0,1,2,3,0,1,2]})
    left,right = pair_indices(frame)
    errors = np.arange(7,dtype=float)
    weights = np.bincount(np.r_[left,right],minlength=len(frame))
    pair_mse = np.mean(.5*errors[left]**2+.5*errors[right]**2)
    assert np.average(errors**2,weights=weights) == pytest.approx(pair_mse)


def test_soh_scoring_rejects_broadcasted_predictions():
    from xjtu_pikan_matched_upgrade import score

    with pytest.raises(ValueError, match="aligned vectors"):
        score(np.array([0.9, 0.8]), np.array([[0.9], [0.8]]))


def test_full_profile_includes_last_reading_without_label_features():
    from torch.utils.data import DataLoader, TensorDataset
    from xjtu_ncm_full_history import full_history_tensors
    from xjtu_physics_matched import windows

    def encode(last_voltage, label):
        rows = np.zeros((3, 8), dtype=np.float32)
        rows[:, -1] = [0, 1, 2]
        rows[-1, 0] = last_voltage
        left, right = rows[:-1], rows[1:]
        cells = np.array(["a", "a"])
        local, = windows(left, right, cells, np.arange(2), length=2, last_only=True)
        labels = torch.full((2, 1), label)
        data = {"test": DataLoader(TensorDataset(torch.from_numpy(left), torch.from_numpy(right), labels, labels)),
                "sample_cells": {"test": cells}}
        prepared = {"test": (local, None, labels, None, None)}
        return full_history_tensors(data, prepared, torch.device("cpu"), 4)["test"][0][0][0]

    initial = encode(3., .9)
    changed = encode(4., .9)
    torch.testing.assert_close(initial, encode(3., .7))
    torch.testing.assert_close(initial[1], changed[1])
    assert not torch.equal(initial[0], changed[0])


def test_compact_ncm_search_keeps_profile_inside_budget():
    from xjtu_ncm_compact import sparse_weights

    target = np.array([.81, .82, .83, .84, .85, .86])
    bank = {f"seed {i}": target + np.roll(np.array([-.04, .05, .01, -.02, .03, .01]), i)
            for i in range(6)}
    bank["profile"] = target + .04
    _, weights = sparse_weights(bank, target, cap=3, required="profile")
    assert 1 <= len(weights) <= 3
    assert weights["profile"] >= .1
    assert sum(weights.values()) == pytest.approx(1)


def test_scoring_matches_capacity_by_battery_and_cycle(tmp_path, monkeypatch):
    import pikan_all_blend_subsets as scoring

    root = tmp_path / "Data"
    root.mkdir()
    a, b = root / "a.csv", root / "b.csv"
    pd.DataFrame({"capacity": [2.0, 1.8]}).to_csv(a, index=False)
    pd.DataFrame({"capacity": [1.6, 1.4]}).to_csv(b, index=False)
    monkeypatch.setattr(scoring, "REPO", tmp_path)
    test = pd.DataFrame({"cell": ["b.csv", "a.csv", "b.csv"], "cycle": [1, 0, 0]})
    scored = scoring.score_targets(test, [a, b], 2.0)
    np.testing.assert_allclose(scored.target, [0.7, 1.0, 0.8])
    assert "target" not in test

    with pytest.raises(ValueError, match="Invalid test cycle"):
        scoring.score_targets(test.assign(cycle=[-1, 0, 0]), [a, b], 2.0)


@pytest.mark.skipif(not (ROOT/'manifest.json').exists(), reason='Pinned optional author source not downloaded')
def test_author_pikan_dimensions_and_backward():
    torch.set_num_threads(2)
    module = author_module()
    args = SimpleNamespace(save_folder=None,log_dir=None,warmup_lr=.0005,lr_F=.001,
                           warmup_epochs=1,epochs=2,lr=.001,final_lr=.0001,alpha=.1,beta=.05)
    model = module.PIKAN_opt(args)
    assert model.solution_u.encoder.layers[0].in_features == 17
    assert model.dynamical_F.layers[0].in_features == 34
    assert sum(p.numel() for p in model.solution_u.parameters()) == 75960
    assert sum(p.numel() for p in model.dynamical_F.parameters()) == 57000
    prediction,residual = model(torch.randn(4,17))
    assert prediction.shape == residual.shape == (4,1)
    (prediction.square().mean()+residual.square().mean()).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    for handler in list(model.logger.handlers):
        handler.close(); model.logger.removeHandler(handler)
