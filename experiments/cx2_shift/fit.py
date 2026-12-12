"""Refit the existing six-cell model, preserving its validation choice."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

from experiments.long_holdout import source as original
from experiments.long_holdout.fit import development, read
from experiments.long_holdout.lock import locked
from soh.online.estimators import network_predictions
from .source import PLAN, ROOT, TEST, digest


def hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in ("source.py", "signals.py", "fit.py", "protocol.json", "sources.json")}


def freeze(train, data):
    config = locked(original.ROOT / "results", train)
    old = set(original.TEST)
    if old.intersection(TEST) or set(PLAN["train"]).intersection(TEST):
        raise ValueError("Reused holdout cell")
    if (config["weights"] != PLAN["main"] or config["seeds"] != PLAN["seeds"]
            or list(config["training"]) != PLAN["train"]):
        raise ValueError("The original validation choice must stay fixed")
    return dict(plan=PLAN, code=hashes(), query=digest(data / "test.csv.gz"),
                train=config["inputs"], oof=config["oof"])


def predict(train, data, out):
    lock = freeze(train, data)
    x, y = development(train)
    query = read(data / "test.csv.gz")
    order = query.pop("order")
    if x.shape != (13150,72) or list(query) != list(x) or set(query.index.get_level_values("cell")) != set(TEST):
        raise ValueError("Wrong source or target inputs")
    with (out / "plan.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(lock, f, indent=2)
    ids = x.index.get_level_values("cell")
    w = 1 / ids.value_counts().loc[ids].to_numpy()
    w /= w.mean()
    print(x.shape, query.shape, flush=True)
    records = []
    for seed in PLAN["seeds"]:
        model = CatBoostRegressor(iterations=460, depth=6, learning_rate=.075, l2_leaf_reg=4,
                                  random_seed=seed, thread_count=2, allow_writing_files=False,
                                  loss_function="RMSE", verbose=False)
        model.fit(x, y * 100, sample_weight=w)
        network = network_predictions(x, y, query, w, seed)
        result = pd.DataFrame(dict(balance_240=network["balance_240"],
                                   direct_catboost=model.predict(query, thread_count=2)/100,
                                   q=query.q, anchor=query.anchor, order=order, seed=seed),
                              index=query.index)
        records.append(result)
        print("Saved in memory", seed, flush=True)
    pd.concat(records).to_csv(out / "predictions.csv.gz")
    seal = {p:digest(out / p) for p in ("plan.json", "predictions.csv.gz")}
    (out / "seal.json").write_text(json.dumps(seal, indent=2), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=Path("runs/cx2_shift"))
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    with threadpool_limits(3):
        predict(args.train, args.data, args.out)
