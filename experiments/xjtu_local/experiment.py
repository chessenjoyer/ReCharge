"""Within-regime ExtraTrees on matched Peng labels, with an optional Ridge age trend."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from experiments.xjtu_blind_boost.experiment import COLUMNS, features, signals
from experiments.xjtu_pooled.protocol import GROUPS, KEY, NOMINAL_AH, Protocol
from experiments.xjtu_separate_boost.experiment import sampled_labels, write_predictions
from soh.metrics import pooled_scores
from soh.peng.data import targets, training_context
from soh.peng.protocol import locked

OUT = Path(__file__).parent / "results"
MATCHED = OUT.parents[1] / "xjtu_separate_boost/results"
PARAMS = dict(n_estimators=96, min_samples_leaf=4, max_features=.45, n_jobs=3)
VIEWS = ("raw", "prefix", "compact")
VARIANTS = [v + suffix for v in VIEWS for suffix in ("", "_residual")]


def design(cells, view):
    age = np.concatenate([cell.rows for cell in cells]) / 500.
    trend = np.column_stack((age, np.sqrt(age), age ** 2))
    if view == "raw":
        inputs = np.vstack([cell.X for cell in cells])
    else:
        inputs = np.vstack([features(cell, view) for cell in cells])
    return np.column_stack((inputs, age)), trend


def predict(source, query, api, manifest, audit, group, fold, seed, variants):
    if {cell.cell_id for cell in source} & {cell.cell_id for cell in query}:
        raise ValueError("Overlapping train and query cells")
    n = sum(len(c.rows) for c in source)
    sample_seed = seed if fold == "refit" else 0
    idx, record = training_context(api, np.zeros(n), sample_seed, manifest)
    if len(idx) != min(2048, n) or len(np.unique(idx)) != len(idx):
        raise ValueError("Unexpected sample")
    audit.append(dict(group=group, fold=str(fold), seed=sample_seed, **record))
    y, weights = sampled_labels(source, idx)
    for name in variants:
        view = name.removesuffix("_residual")
        x, age = design(source, view)
        z, now = design(query, view)
        prior, target = 0., y
        if name.endswith("_residual"):
            ridge = Ridge(alpha=.1).fit(age[idx], y, sample_weight=weights)
            prior = ridge.predict(now)
            target = y - ridge.predict(age[idx])
        model = ExtraTreesRegressor(random_state=seed, **PARAMS)
        model.fit(x[idx], target, sample_weight=weights)
        yield name, prior + model.predict(z)


def check_contexts(audit, refit):
    expected = pd.read_csv(MATCHED / "contexts.csv", dtype={"fold": str})
    keys = ["group", "fold", "seed"]
    ref = expected[(expected.fold == "refit") == refit]
    pd.testing.assert_frame_equal(pd.DataFrame(audit).set_index(keys).sort_index(),
                                  ref.set_index(keys).sort_index())
    name = "refit_contexts.csv" if refit else "contexts.csv"
    pd.DataFrame(audit).to_csv(OUT / name, index=False)


def choose(scores):
    loss = scores.rmse_pp + scores.mape_pct
    return scores.loc[loss.groupby(scores.group).idxmin()].set_index("group").model.to_dict()


def select(protocol, manifests):
    parts, rows, audit = {}, [], []
    for group in GROUPS:
        records = json.loads((manifests / group / "selection.json").read_bytes())["folds"]
        frames = []
        for fold in range(3):
            source, held = protocol.split(fold)
            train, valid = source[group], held[group]
            block = protocol.rows(valid).assign(fold=fold, target=targets(valid, NOMINAL_AH))
            for name, result in predict(train, valid, protocol.api, records[fold], audit,
                                        group, fold, 42, VARIANTS):
                block[name] = result
            frames.append(block)
        part = pd.concat(frames).set_index(KEY, verify_integrity=True).sort_index()
        for name in VARIANTS:
            rmse, mape = pooled_scores(part.target, part[name])
            rows.append(dict(group=group, model=name, rmse_pp=rmse, mape_pct=mape))
        parts[group] = part
        print(group, "finished", flush=True)
    check_contexts(audit, False)
    scores = pd.DataFrame(rows)
    selected = choose(scores)
    locked(OUT / "plan.json", dict(roster=protocol.manifest(), parameters=PARAMS, selected=selected))
    scores.to_csv(OUT / "trials.csv", index=False)
    frames = [part[["fold", "target"]].assign(prediction=part[selected[g]]) for g, part in parts.items()]
    write_predictions(frames, OUT / "validation.csv.gz")
    print(selected, flush=True)


def score(protocol, manifests):
    selected = choose(pd.read_csv(OUT / "trials.csv"))
    plan = json.loads((OUT / "plan.json").read_bytes())
    if plan != dict(roster=protocol.manifest(), parameters=PARAMS, selected=selected):
        raise ValueError("Selection differs from validation")
    audit, frames = [], []
    for group in GROUPS:
        train = protocol.development[group]
        held = [signals(path) for path in protocol.heldout[group]]
        records = json.loads((manifests / group / "contexts.json").read_bytes())
        block = protocol.rows(held).set_index(KEY, verify_integrity=True)
        for seed in range(5):
            _, estimate = next(predict(train, held, protocol.api, records[str(seed)], audit,
                                       group, "refit", seed, [selected[group]]))
            block[f"prediction__s{seed}"] = estimate
        frames.append(block)
    check_contexts(audit, True)
    write_predictions(frames, OUT / "test.csv.gz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("select", "score"), required=True)
    parser.add_argument("--artifacts", type=Path, default=Path("../artifacts"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        data = Protocol(args.artifacts)
        if list(data.api.data.FEATURE_COLS) != COLUMNS:
            raise ValueError("Unexpected signal order")
        (select if args.stage == "select" else score)(data, args.artifacts / "soh_peng_full_20261201")
