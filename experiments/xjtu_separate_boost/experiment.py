"""Fit direct CatBoost within each XJTU regime on Peng's exact sampled rows."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

from experiments.xjtu_pooled.protocol import GROUPS, KEY, NOMINAL_AH, Protocol, flatten
from experiments.xjtu_transfer_boost.audit_online import shadow_inputs
from experiments.xjtu_transfer_boost.experiment import PARAMS, SEEDS, TREES, prefix_features
from soh.metrics import pooled_scores
from soh.peng.data import cell_rows, targets, training_context
from soh.peng.protocol import locked

OUT = Path(__file__).parent / "results"
MODEL = "separate_boost_2048"


def features(group, source, cells):
    """Only sensors of the current cell and training peers from the same regime."""
    peers = {c.cell_id: (c.rows, prefix_features(c)[:, :23]) for c in source}
    blocks = []
    for cell in cells:
        x = prefix_features(cell)
        reference = []
        for name, (rows, signals) in peers.items():
            if name == cell.cell_id:
                continue
            indices = rows.searchsorted(cell.rows, side="right") - 1
            if (indices < 0).any():
                raise ValueError(f"{name}: no earlier sensor reading")
            reference.append(signals[indices])
        delta = x[:, :23] - np.median(reference, axis=0)
        tags = np.tile([group == label for label in GROUPS], (len(x), 1))
        blocks.append(np.column_stack((x, tags, delta)))
    return np.vstack(blocks)


def sampled_labels(train, selected):
    """Read the selected capacities in the exact order returned by Peng's sampler."""
    ids, offsets = cell_rows(train)
    names, rows = ids[selected], offsets[selected]
    y = np.empty(len(selected))
    for cell in train:
        mask = names == cell.cell_id
        keep = set(rows[mask] + 1)
        values = pd.read_csv(cell.path, usecols=["capacity"],
                             skiprows=lambda line: line > 0 and line not in keep)
        y[mask] = values.capacity.to_numpy()[np.argsort(np.argsort(rows[mask]))] / NOMINAL_AH
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("Invalid sampled capacity")
    _, inverse, counts = np.unique(names, return_inverse=True, return_counts=True)
    weight = 1.0 / counts[inverse]
    return y, weight / weight.mean()


def fit(protocol, group, train, query, fold, seed, trees, manifest, audit):
    train_ids = {c.cell_id for c in train}
    if train_ids & {c.cell_id for c in query}:
        raise ValueError("Training battery in query")
    if any(protocol.group_of[c.cell_id] != group for c in train + query):
        raise ValueError("Cross-regime training is disabled")
    sample_seed = 0 if fold != "refit" else seed
    n = sum(len(c.rows) for c in train)
    selected, record = training_context(protocol.api, np.zeros(n), sample_seed, manifest)
    if len(np.unique(selected)) != len(selected) or len(selected) != min(n, 2048):
        raise ValueError("Invalid Peng sample")
    audit.append(dict(group=group, fold=fold, seed=sample_seed, **record))
    y, weights = sampled_labels(train, selected)
    x = features(group, train, train)[selected]
    model = CatBoostRegressor(**PARAMS, iterations=trees, random_seed=seed)
    return model.fit(x, y, sample_weight=weights)


def write_predictions(parts, path):
    frame = pd.concat(parts, verify_integrity=True).sort_index()
    frame.to_csv(path, compression={"method": "gzip", "mtime": 0})


def select(protocol, manifests, audit):
    parts, trials, plan = [], [], {}
    for group in GROUPS:
        records = json.loads((manifests / group / "selection.json").read_bytes())["folds"]
        folds = []
        for fold in range(3):
            source, held = protocol.split(fold)
            train, valid = source[group], held[group]
            model = fit(protocol, group, train, valid, fold, 42, max(TREES), records[fold], audit)
            x = features(group, train, valid)
            frame = protocol.rows(valid).assign(fold=fold)
            for n in TREES:
                frame[str(n)] = model.predict(x, ntree_end=n, thread_count=3)
            frame["target"] = targets(valid, NOMINAL_AH)
            folds.append(frame)
        frame = pd.concat(folds).set_index(KEY, verify_integrity=True).sort_index()
        errors = {n: pooled_scores(frame.target, frame[str(n)]) for n in TREES}
        best = min(errors, key=errors.get)
        trials.extend(dict(group=group, trees=n, rmse_pp=r, mape_pct=m) for n, (r, m) in errors.items())
        print(group, best, errors[best], flush=True)
        plan[group] = dict(trees=best, validation_seed=42, sample_seed=0,
                           test_seeds=list(SEEDS), parameters=PARAMS, roster=protocol.manifest()[group])
        parts.append(frame[["target", "fold", str(best)]].rename(columns={str(best): MODEL}))
    locked(OUT / "selection.json", plan)
    pd.DataFrame(trials).to_csv(OUT / "trials.csv", index=False)
    write_predictions(parts, OUT / "validation.csv.gz")


def refit(protocol, manifests, audit):
    plan = json.loads((OUT / "selection.json").read_bytes())
    source, held = protocol.split(None)
    parts, checks = [], []
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        shadow = shadow_inputs(protocol, held, Path(tmp))
        for group in GROUPS:
            train, query = source[group], held[group]
            records = json.loads((manifests / group / "contexts.json").read_bytes())
            n = plan[group]["trees"]
            x = features(group, train, query)
            shorter = [replace(c, X=c.X[:len(c.X)//2], rows=c.rows[:len(c.X)//2]) for c in shadow[group]]
            subset = features(group, train, shorter)
            keep = np.concatenate([np.arange(len(c.rows)) < len(c.rows)//2 for c in query])
            np.testing.assert_array_equal(x[keep], subset)
            block = protocol.rows(query)
            for seed in SEEDS:
                model = fit(protocol, group, train, query, "refit", seed, n, records[str(seed)], audit)
                pred = model.predict(x, thread_count=3)
                check = model.predict(subset, thread_count=3)
                np.testing.assert_array_equal(pred[keep], check)
                checks.append(dict(group=group, seed=seed, checked=len(check),
                                   max_delta=float(np.max(np.abs(pred[keep] - check)))))
                block[f"{MODEL}__s{seed}"] = pred
            parts.append(block)
            print(group, "refit complete", flush=True)
    table = pd.concat(parts, ignore_index=True)
    if len(table) != 5587 or not np.isfinite(table.drop(columns=KEY)).all().all():
        raise ValueError("Incomplete held-out forecasts")
    table.insert(len(KEY), "target", targets(flatten(held), NOMINAL_AH))
    pd.DataFrame(checks).to_csv(OUT / "prefix_checks.csv", index=False)
    pd.DataFrame(audit).to_csv(OUT / "contexts.csv", index=False)
    write_predictions([table.set_index(KEY, verify_integrity=True)], OUT / "test.csv.gz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        protocol = Protocol(args.artifacts)
        manifests = args.artifacts / "soh_peng_full_20261201"
        audit = []
        select(protocol, manifests, audit)
        refit(protocol, manifests, audit)
