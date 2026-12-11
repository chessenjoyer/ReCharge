"""Fit one regime-blind CatBoost on causal charge histories from all six XJTU regimes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

from experiments.xjtu_pooled.protocol import GROUPS, KEY, NOMINAL_AH, Protocol, flatten
from experiments.xjtu_transfer_boost.experiment import prefix_features
from soh.metrics import pooled_scores
from soh.peng.data import Cell, targets
from soh.peng.protocol import locked

OUT = Path(__file__).parent / "results"
COLUMNS = ["voltage mean", "voltage std", "voltage kurtosis", "voltage skewness",
           "CC Q", "CC charge time", "voltage slope", "voltage entropy",
           "current mean", "current std", "current kurtosis", "current skewness",
           "CV Q", "CV charge time", "current slope", "current entropy"]
VIEWS = ("prefix", "multiscale", "compact")
TREES = (150, 300, 500, 750)
DEPTHS = (4, 6)
PARAMS = dict(thread_count=3, verbose=False, allow_writing_files=False, learning_rate=.055,
              l2_leaf_reg=6, rsm=.55, border_count=96)


def features(cell, view):
    """Update within each cell. The input does not include labels or cell metadata."""
    x = cell.X
    if x.shape != (len(cell.rows), 16) or not np.isfinite(x).all() or np.any(np.diff(cell.rows) <= 0):
        raise ValueError("Expected 16 finite charge signals ordered by source row")
    base = prefix_features(cell)
    if view == "prefix":
        return base
    if view not in VIEWS:
        raise ValueError(view)
    cc, tcc, cv, tcv = x[:, 4], x[:, 5], x[:, 12], x[:, 13]
    vdrop = 4.2 - x[:, 0]
    ratio = cv / np.maximum(cc, 1e-8)
    shape = np.column_stack((x[:, 9] / np.maximum(x[:, 8], 1e-8), tcv * x[:, 14],
                             vdrop / np.maximum(x[:, 1], 1e-8), ratio, tcv + tcc))
    observed = np.column_stack((base[:, [0, 3, 4, 6, 8, 10, 11, 12, 13, 16, 19, 20]], shape))
    readings = pd.DataFrame(observed)
    short = readings.ewm(span=5, adjust=False).mean().to_numpy()
    long = readings.ewm(span=35, adjust=False).mean().to_numpy()
    reference = long[np.minimum(11, np.arange(len(long)))]
    shift = (short - reference) / np.maximum(abs(reference), .001)
    if view == "compact":
        return np.column_stack((short, short - long, shift, base[:, -3:]))
    return np.column_stack((base, shape, short, long, short - long, shift))


def train(cells, view, depth, trees, seed):
    x = np.concatenate([features(c, view) for c in cells])
    weights = np.concatenate([np.full(len(c.X), 1 / len(c.X)) for c in cells])
    regressor = CatBoostRegressor(**PARAMS, iterations=trees, depth=depth, random_seed=seed)
    return regressor.fit(x, targets(cells, NOMINAL_AH), sample_weight=weights / weights.mean())


def choose(scores):
    macro = scores.groupby(["view", "depth", "trees"])[["rmse_pp", "mape_pct"]].mean()
    view, depth, trees = macro.sum(axis=1).idxmin()
    return dict(view=view, depth=int(depth), trees=int(trees))


def save(frame, name):
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Non-finite predictions")
    frame.sort_index().to_csv(OUT / name, compression={"method": "gzip", "mtime": 0})


def select(protocol):
    folds, trials = [], []
    for fold in range(3):
        source, valid = map(flatten, protocol.split(fold))
        if {c.cell_id for c in source} & {c.cell_id for c in valid}:
            raise ValueError("Cell overlap")
        frame = protocol.rows(valid).set_index(KEY, verify_integrity=True)
        frame["fold"], frame["target"] = fold, targets(valid, NOMINAL_AH)
        for view in VIEWS:
            query = np.concatenate([features(c, view) for c in valid])
            for depth in DEPTHS:
                model = train(source, view, depth, max(TREES), 42)
                for n in TREES:
                    frame[f"{view}_{depth}_{n}"] = model.predict(query, ntree_end=n, thread_count=3)
                print(fold, view, depth, flush=True)
        folds.append(frame)
    oof = pd.concat(folds, verify_integrity=True).sort_index()
    if len(oof) != 17559 or oof.index.unique("cell").size != 42:
        raise ValueError("Incomplete OOF roster")
    for key in oof.columns[2:]:
        view, depth, n = key.split("_")
        for group in GROUPS:
            part = oof.xs(group)
            rmse, mape = pooled_scores(part.target, part[key])
            trials.append(dict(view=view, depth=int(depth), trees=int(n), group=group,
                               rmse_pp=rmse, mape_pct=mape))
    scores = pd.DataFrame(trials)
    best = choose(scores)
    locked(OUT / "plan.json", dict(roster=protocol.manifest(), parameters=PARAMS, selected=best))
    scores.to_csv(OUT / "trials.csv", index=False)
    save(oof[["fold", "target"]].assign(prediction=oof["{view}_{depth}_{trees}".format(**best)]),
         "validation.csv.gz")
    print(best, flush=True)


def signals(path):
    x = pd.read_csv(path, usecols=COLUMNS)[COLUMNS].to_numpy(dtype=float)
    rows = np.flatnonzero(np.isfinite(x).all(axis=1))
    return Cell(path.stem, None, x[rows], rows)


def refit(protocol):
    best = choose(pd.read_csv(OUT / "trials.csv"))
    plan = json.loads((OUT / "plan.json").read_bytes())
    if plan != dict(roster=protocol.manifest(), parameters=PARAMS, selected=best):
        raise ValueError("Training plan differs from validation")
    source = flatten(protocol.development)
    held = [signals(path) for group in GROUPS for path in protocol.heldout[group]]
    if {c.cell_id for c in source} & {c.cell_id for c in held}:
        raise ValueError("Cell overlap")
    frame = protocol.rows(held).set_index(KEY, verify_integrity=True)
    query = np.concatenate([features(c, best["view"]) for c in held])
    for seed in range(5):
        model = train(source, seed=seed, **best)
        frame[f"prediction__s{seed}"] = model.predict(query, thread_count=3)
    save(frame, "test.csv.gz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("select", "refit"), required=True)
    parser.add_argument("--artifacts", type=Path, default=Path("../artifacts"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        data = Protocol(args.artifacts)
        if list(data.api.data.FEATURE_COLS) != COLUMNS:
            raise ValueError("Unexpected charge signal order")
        (select if args.stage == "select" else refit)(data)
