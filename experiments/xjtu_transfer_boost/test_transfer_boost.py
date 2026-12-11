from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from experiments.xjtu_transfer_boost import experiment as exp
from soh.peng.data import Cell


def test_prefix_features_match_after_truncation():
    x = np.random.default_rng(42).uniform(0.1, 1, (100, 16))
    cell = Cell("one", None, x, np.arange(len(x)))
    full = exp.prefix_features(cell)
    for stop in (1, 6, 7, 8, 24, 55):
        prefix = replace(cell, X=x[:stop], rows=cell.rows[:stop])
        np.testing.assert_array_equal(full[:stop], exp.prefix_features(prefix))


def test_heldout_targets_are_never_requested_and_anchors_exclude_self(monkeypatch):
    source, query, labels, groups = {}, {}, {}, {}
    for group in exp.GROUPS:
        cells = [Cell(f"{group}_{i}", None, np.ones((10, 16)), np.arange(10)) for i in range(3)]
        groups.update({c.cell_id: group for c in cells})
        source[group], query[group] = cells[:2], cells[2:]
        labels[cells[0].cell_id], labels[cells[1].cell_id] = 0.8, 0.9

    def targets(cells, nominal):
        return np.full(10, labels[cells[0].cell_id])

    monkeypatch.setattr(exp, "targets", targets)
    _, y, anchor, _, _, prior = exp.design(SimpleNamespace(group_of=groups), source, query)
    np.testing.assert_allclose(anchor, 1.7 - y)
    np.testing.assert_allclose(prior, 0.85)
