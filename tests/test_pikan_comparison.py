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
