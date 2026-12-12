"""Controls for the 92-feature XJTU experiment. One fixed protocol, no tuning on held-out cells."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

from experiments.xjtu_frontier import run_charge as trial
from soh.online.selection import combine, metrics
from soh.peng.data import author_api


def controls(x, y, query, seed, author):
    train_ids = x.index.get_level_values("cell")
    if set(train_ids) & set(query.index.get_level_values("cell")):
        raise ValueError("Overlapping batteries")
    if not x.columns.equals(query.columns) or x.shape[1] != 92 or not np.isfinite(y).all():
        raise ValueError("Invalid features or targets")
    a, b = x.to_numpy(), query.to_numpy()
    base = a.min(axis=0)
    width = np.ptp(a, axis=0)
    scale = np.where(width > 0, width, 1)
    a, b = [2 * (v - base) / scale - 1 for v in (a, b)]
    result = {"charge": query.q.to_numpy(), "anchor": query.anchor.to_numpy()}
    for key in ("ridge", "gbdt"):
        result[key] = author.models[key](a, y, b, seed)
        result[key + "_residual"] = (query.anchor.to_numpy()
            + author.models[key](a, y-x.anchor.to_numpy(), b, seed))
    weights = 1. / train_ids.value_counts().loc[train_ids].to_numpy()
    for key in ["direct", "q"]:
        model = CatBoostRegressor(iterations=460, depth=6, learning_rate=.075, l2_leaf_reg=4,
                                  loss_function="RMSE", random_seed=seed, thread_count=2,
                                  allow_writing_files=False, verbose=False)
        offset = x.q.to_numpy() if key == "q" else 0.
        model.fit(x, 100*(y-offset), sample_weight=weights/weights.mean())
        result["cat_"+key] = model.predict(query, thread_count=2)/100 + (query.q if key == "q" else 0.)
    return pd.DataFrame(result, index=query.index)


def validate(x, y, out, author):
    folds = x.index.get_level_values("cell").map(trial.FOLDS)
    result = []
    for fold in sorted(set(folds)):
        mask = folds == fold
        result.append(controls(x[~mask], y[~mask], x[mask], 42, author))
        print("validated fold", fold, flush=True)
    table = pd.concat(result).loc[x.index]
    table.to_csv(out/"controls_oof.csv.gz")
    existing = trial.load_table(trial.RESULTS/"validation.csv.gz").loc[x.index]
    np.testing.assert_array_equal(existing["anchor"], table["anchor"])
    for key in ("balance_240", "balance_rmse", "cyclic_rmse"):
        table[key] = existing[key]
    weights = trial.check_plan(trial.RESULTS)["weights"]
    table["recharge"] = combine(table, weights)
    ids = x.index.get_level_values("cell").to_numpy()
    scores = {key: metrics(table[key].to_numpy()-y, y, ids) for key in table}
    choices = [k for k in scores if k != "recharge"]
    reference = min(choices, key=lambda k: scores[k]["rmse_pp"])
    lock = dict(weights=weights, scores=scores, comparator=reference, seeds=list(trial.SEEDS),
                folds=trial.FOLDS, test=trial.TEST, features=list(x),
                code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (out/"common_plan.json").open("x", encoding="utf-8") as f:
        json.dump(lock, f, indent=2)
    print("Fixed comparison", reference, scores[reference], flush=True)


def fit(data, sources, out):
    if (out/"common_plan.json").exists():
        raise FileExistsError("Use a fresh output directory")
    out.mkdir(exist_ok=True, parents=True)
    author = author_api(sources.resolve() / "peng_srl_soh")
    x = trial.features(data, trial.FOLDS)
    y = trial.load_table(trial.REFERENCE/"validation.csv.gz").loc[x.index, "target"].to_numpy()
    validate(x, y, out, author)
    query = trial.features(data, trial.TEST)
    for seed in trial.SEEDS:
        test = controls(x, y, query, seed, author)
        test.to_csv(out/f"controls_{seed}.csv.gz")
        print("predicted seed", seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Data/cache/frontier"))
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/online_challenge"))
    args = parser.parse_args()
    with threadpool_limits(2):
        fit(args.data, args.sources, args.out)
