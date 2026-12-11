"""Replay held-out predictions with unusable labels and independently truncated histories."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.xjtu_transfer_boost import experiment as exp
from soh.peng.data import read_cells


def shadow_inputs(protocol, test, directory):
    """Keep the original sensor values and row numbers, replace every capacity."""
    shadow = {}
    for group, cells in test.items():
        files = []
        for cell in cells:
            path = directory / cell.path.name
            data = pd.read_csv(cell.path, usecols=protocol.api.data.FEATURE_COLS,
                               dtype=str, keep_default_na=False)
            data["capacity"] = np.resize([np.nan, -1.0, 1000.0], len(data))
            data.to_csv(path, index=False)
            files.append(path)
        shadow[group] = read_cells(files, protocol.rosters[group], protocol.api)
        for original, altered in zip(cells, shadow[group], strict=True):
            np.testing.assert_array_equal(original.rows, altered.rows)
            np.testing.assert_array_equal(original.X, altered.X)
    return shadow


def check_references(train, test):
    """No training peer starts after the earliest retained query row."""
    sources = {c.cell_id for c in exp.flatten(train)}
    heldout = {c.cell_id for c in exp.flatten(test)}
    if len(sources) != 42 or len(heldout) != 13 or sources & heldout:
        raise ValueError("Invalid train/test roster")
    for group, cells in test.items():
        for cell in cells:
            for peer in train[group]:
                idx = peer.rows.searchsorted(cell.rows, side="right") - 1
                if (idx < 0).any() or (peer.rows[idx] > cell.rows).any():
                    raise ValueError(f"{peer.cell_id}: later feature used in {cell.cell_id}")


def inputs(protocol, train, query, full):
    data = exp.design(protocol, train, query)
    for before, after in zip(full[:4], data[:4], strict=True):
        np.testing.assert_array_equal(before, after)
    index = protocol.rows(exp.flatten(query)).set_index(exp.KEY, verify_integrity=True).index
    return index, data[4], data[5]


def audit(protocol, seed):
    plan = json.loads((exp.OUT / "plan.json").read_bytes())
    digest = hashlib.sha256(Path(exp.__file__).read_bytes()).hexdigest()
    if plan["roster"] != protocol.manifest() or plan["source_sha256"] != digest:
        raise ValueError("Audit must replay the frozen protocol")
    if seed not in plan["test_seeds"] or plan["parameters"] != exp.PARAMS:
        raise ValueError("The audit does not match the saved run")
    train, test = protocol.split(None)
    check_references(train, test)
    full = exp.design(protocol, train, test)
    index = protocol.rows(exp.flatten(test)).set_index(exp.KEY, verify_integrity=True).index
    saved = pd.read_csv(exp.OUT / "test.csv.gz", usecols=lambda col: col != "target")
    saved = saved.set_index(exp.KEY, verify_integrity=True)
    pd.testing.assert_index_equal(index.sort_values(), saved.index)
    cases = []
    with TemporaryDirectory(dir=exp.OUT.parent) as tmp:
        shadow = shadow_inputs(protocol, test, Path(tmp))
        cases.append(inputs(protocol, train, shadow, full))
        # Every retained query row gets a separate feature computation ending at that row.
        for cell in exp.flatten(shadow):
            direct = exp.prefix_features(cell)
            for stop in range(1, len(cell.X) + 1):
                part = replace(cell, rows=cell.rows[:stop], X=cell.X[:stop])
                np.testing.assert_array_equal(exp.prefix_features(part)[-1], direct[stop - 1])
        for cut in (1, 6, 7, 8, 20, 21, .25, .50, -1):
            query = {}
            for group, cells in shadow.items():
                query[group] = []
                for cell in cells:
                    stop = int(len(cell.rows) * cut) if isinstance(cut, float) else cut
                    query[group].append(replace(cell, rows=cell.rows[:stop], X=cell.X[:stop]))
            cases.append(inputs(protocol, train, query, full))

    positions = np.concatenate([index.get_indexer(keys) for keys, _, _ in cases])
    if np.any(positions < 0):
        raise ValueError("A truncated history changed the evaluation keys")
    # CatBoost receives separate rows, so one refit can evaluate all prefix lengths.
    x = np.concatenate([values for _, values, _ in cases])
    prior = np.concatenate([values for _, _, values in cases])
    np.testing.assert_array_equal(x, full[4][positions])
    np.testing.assert_array_equal(prior, full[5][positions])
    for family, trees in plan["selected"].items():
        original = exp.forecast(full, family, seed, [trees])[trees]
        replay = exp.forecast((*full[:4], x, prior), family, seed, [trees])[trees]
        np.testing.assert_allclose(original, saved.loc[index, f"{family}__s{seed}"], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(replay, original[positions])
        print(f"{family}, seed {seed}: {len(index)} original rows, {len(positions)} replay rows, "
              "unchanged predictions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("../../artifacts"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    with threadpool_limits(1):
        audit(exp.Protocol(args.artifacts), args.seed)
