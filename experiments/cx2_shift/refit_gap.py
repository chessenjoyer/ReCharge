"""Refit the frozen methods on the same six cells for the input sensitivity check."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

from experiments.long_holdout.fit import development, read
from soh.online.estimators import network_predictions
from .fit import freeze
from .source import PLAN, ROOT, digest


def sensitivity(train, data, out):
    saved = json.loads((out / "plan.json").read_bytes())
    if freeze(train, data) != saved:
        raise ValueError("Mismatched primary protocol")
    x, y = development(train)
    query = read(data / "test_capped.csv.gz").drop(columns="order")
    original = read(data / "test.csv.gz").drop(columns="order")
    pd.testing.assert_index_equal(original.index, query.index)
    pd.testing.assert_frame_equal(original.loc["CX2_8"], query.loc["CX2_8"])
    ids = x.index.get_level_values("cell")
    w = 1 / ids.value_counts().loc[ids].to_numpy()
    w /= w.mean()
    frames = []
    for seed in PLAN["seeds"]:
        model = CatBoostRegressor(iterations=460, depth=6, learning_rate=.075, l2_leaf_reg=4,
                                  random_seed=seed, thread_count=2, allow_writing_files=False,
                                  loss_function="RMSE", verbose=False)
        model.fit(x, y * 100, sample_weight=w)
        network = network_predictions(x, y, query, w, seed)
        result = pd.DataFrame(dict(balance_240=network["balance_240"],
                                   direct_catboost=model.predict(query, thread_count=2)/100,
                                   q=query.q, anchor=query.anchor, seed=seed),
                              index=query.index)
        frames.append(result)
        print("Alternate predictions", seed, flush=True)
    table = pd.concat(frames)
    table.to_csv(out / "capped.csv.gz")
    check = {"query": digest(data / "test_capped.csv.gz"), "pred": digest(out / "capped.csv.gz")}
    for name in ("sensitivity.json", "gap.py", "refit_gap.py"):
        check[name] = hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    with (out / "gap_seal.json").open("x", encoding="utf-8") as file:
        json.dump(check, file, indent=2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=Path("runs/cx2_shift"))
    args = cli.parse_args()
    torch.set_num_threads(3)
    with threadpool_limits(3):
        sensitivity(args.train, args.data, args.out)
