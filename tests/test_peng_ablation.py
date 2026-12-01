import numpy as np

from benchmarks.peng_online_ablation import ablation, weight_grid


def test_removing_pls_preserves_the_other_components_relative_weights():
    prior = {"weights": {"local_pls8": 0.2, "tree": 0.5, "ridge": 0.3}}
    original = {"weights": {"tree": 1.0}}
    arms = ablation(prior, original)
    for span in (1, 8):
        without = arms[f"without_pls_span{span}"]
        assert without["span"] == span
        assert without["weights"].keys() == {"tree", "ridge"}
        np.testing.assert_allclose(list(without["weights"].values()), [0.625, 0.375])
        assert arms[f"with_pls_span{span}"]["weights"] == prior["weights"]


def test_every_candidate_blend_counts_tabm_as_two_heads():
    names = ["tree", "tabm_raw", "ridge", "net", "kernel", "tabm_history"]
    anchor = dict(tree=.4, ridge=.3, net=.2, tabm_raw=.1)
    weights = weight_grid(names, [anchor])
    assert (weights >= 0).all()
    np.testing.assert_allclose(weights.sum(axis=1), 1.)
    assert ((weights > 0) @ np.array([1, 2, 1, 1, 1, 2]) <= 5).all()
