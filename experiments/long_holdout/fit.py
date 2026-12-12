"""Cell-held-out predictions with an unchanged ReCharge training recipe."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from soh.online.estimators import estimate
from .signals import KEY
from .source import FOLDS, PLAN, TEST


def read(path):
    return pd.read_csv(path, float_precision="round_trip").set_index(KEY, verify_integrity=True)


def fit(x, y, query, seed):
    table = estimate(x, y, query, seed)
    cells = x.index.get_level_values("cell")
    w = 1 / cells.value_counts().loc[cells].to_numpy()
    direct = CatBoostRegressor(iterations=460, depth=6, learning_rate=.075, l2_leaf_reg=4,
                               random_seed=seed, thread_count=2, allow_writing_files=False,
                               loss_function="RMSE", verbose=False)
    direct.fit(x, y * 100, sample_weight=w/w.mean())
    table["direct_catboost"] = direct.predict(query, thread_count=2)/100
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10))
    table["ridge"] = ridge.fit(x, y).predict(query)
    table["q"] = query.q
    return table


def development(data):
    x = read(data / "dev.csv.gz").drop(columns="order")
    y = read(data / "training.csv").target
    if set(x.index.get_level_values("cell")) != set(FOLDS):
        raise ValueError("Invalid development cells")
    return x.loc[y.index], y.to_numpy()


def validate(data, out):
    if (out / "validation.csv.gz").exists():
        raise FileExistsError("Use a new folder for training")
    x, y = development(data)
    fold = x.index.get_level_values("cell").map(FOLDS)
    parts = []
    for k in range(3):
        m = fold == k
        parts.append(fit(x[~m], y[~m], x[m], PLAN["selection_seed"]))
        print("Validation", k, len(parts[-1]), flush=True)
    table = pd.concat(parts, verify_integrity=True).loc[x.index]
    table.assign(target=y).to_csv(out / "validation.csv.gz")


def predict(data, out):
    from .lock import locked, save_predictions

    plan = locked(out, data)
    x, y = development(data)
    query = read(data / "test.csv.gz")
    order = query.pop("order")
    if set(query.index.get_level_values("cell")) != set(TEST):
        raise ValueError("Wrong test roster")
    frames = []
    for seed in plan["seeds"]:
        predictions = fit(x, y, query, seed)
        frames.append(predictions.assign(seed=seed, order=order))
        print("Predicted", seed, len(predictions), flush=True)
    save_predictions(pd.concat(frames), out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validate", "predict"))
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=Path("runs/cx2"))
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    with threadpool_limits(2):
        {"validate": validate, "predict": predict}[args.stage](args.data, args.out)
