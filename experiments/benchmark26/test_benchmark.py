import json

import numpy as np
import pandas as pd
import pytest
import torch

from . import protocol, score, selection, sequence, sessions, transfer


def frame(cell, count):
    index = pd.MultiIndex.from_product([[cell],range(count)],names=["cell","original_row"])
    return pd.DataFrame({"q": np.linspace(.8, 1, count), "age":np.arange(count)/500}, index=index)


def test_online_window_and_training_scale():
    train = frame("a",12)
    q = frame("b",19)
    _, (w,t,prev) = sequence.histories(train, q)
    changed = q.copy()
    changed.iloc[12:]=1.e9
    _, check = sequence.histories(train,changed)
    np.testing.assert_array_equal(w[:12], check[0][:12])
    assert t[-1,0] == pytest.approx(18/11)
    assert w.dtype==t.dtype==np.float32
    assert (prev[0],prev[-1]) == (0,17)
    assert np.unique(w[0]).size == 1
    _, (_,_,prev) = sequence.histories(train, pd.concat([q,frame("c",11)]))
    assert prev[len(q)] == len(q)
    with pytest.raises(ValueError):
        sequence.histories(train, train)
    with pytest.raises(ValueError):
        sequence.histories(train, q.iloc[::-1])


def test_direction_with_recovery():
    u = torch.tensor([.85,.94,.95,.88],dtype=torch.float64)
    y = torch.tensor([.95,.94,.84,.88],dtype=torch.float64)
    assert sequence.direction_penalty(u, y, torch.ones(2)).item() == pytest.approx(.0055)
    assert sequence.direction_penalty(y, y, torch.ones(2)).item() == 0


def test_frozen_predictions_and_validation_only_choice(tmp_path, monkeypatch):
    folder = selection.ROOT
    paths = selection.locations()
    protocol.verify()
    saved = json.loads((folder/"selection.json").read_bytes())
    # No test label table is parsed while selecting a model.
    loader = selection.ref.load_table
    def guard(path):
        assert path != selection.ref.TEST_LABELS
        return loader(path)
    with monkeypatch.context() as context:
        context.setattr(selection.ref,"load_table",guard)
        computed = selection.choose(paths)
    selection.verify_plan(folder/"selection.json",computed)
    saved["weights"]["expanded"] = {"liang":1.0}
    bad = tmp_path/"selection.json"
    bad.write_text(json.dumps(saved))
    with pytest.raises(ValueError,match="Modified validation plan"):
        selection.verify_plan(bad, computed)
    tables = score.score(paths,folder,check=True)
    for _, group in tables["by_cell"].groupby(["model","seed"]):
        assert len(group) == 13 and group.rows.sum()==5587


def test_sc_loss_differentiates_with_fixed_time_input():
    torch.manual_seed(42)
    model = sequence.SequenceModel(3).double().eval()
    x = torch.randn(4,10,3,dtype=torch.float64)
    t = torch.rand(4,1,dtype=torch.float64,requires_grad=True)
    u, r = model(x,t,True)
    loss = u.square().mean() + .7*r.square().mean()
    loss.backward()
    for block in (model.gru, model.head, model.dynamics):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in block.parameters())


def test_source_only_transfer_and_sensitivity():
    cases = []
    for folder in ("transfer", "transfer_capped"):
        root = selection.ROOT/folder
        summary = transfer.score(root)
        pd.testing.assert_frame_equal(pd.read_csv(root/"summary.csv"), summary, atol=1e-10, rtol=0)
        macro = summary[(summary.cell=="macro") & (summary.model=="expanded")]
        assert macro.rows.sum() == 6900
        cases.append(summary[summary.cell.isin(["CX2_8","CX2_35","CX2_38"])])
    pd.testing.assert_frame_equal(*cases, atol=1e-5, rtol=0)


def test_txt_session_order_cannot_change_inputs_or_sequence_windows():
    from experiments.xjtu_paper26.run import windows

    raw = pd.DataFrame(dict(session=np.repeat([0,1],6), row=np.repeat(range(4),3),
                            step=2, t=[0.,60.,420.]*4, i=np.linspace(.5,.8,12), v=[3.5,4.,4.1]*4))
    a = sessions.isolated(raw)
    altered = raw.copy()
    altered.loc[altered.session == 0, "i"] *= 7
    b = sessions.isolated(altered)
    mask = a.index.get_level_values("cell").isin(["raw_1", "capped_1"])
    pd.testing.assert_frame_equal(a.loc[mask], b.loc[mask], check_exact=True)
    np.testing.assert_array_equal(windows(a, 0., 1.)[mask], windows(b, 0., 1.)[mask])
    assert not a.loc[~mask].equals(b.loc[~mask])


def test_session_forecasts_match_locked_plans():
    out = sessions.OUT
    saved = pd.read_csv(out/"summary.csv")
    pd.testing.assert_frame_equal(saved, sessions.score(out), atol=1e-10, rtol=0)
    assert len(saved) == 18 and saved.loc[saved.cell == "macro", "n"].eq(3154).all()
    assert saved.loc[saved.cell == "CX2_4", "n"].eq(1112).all()
