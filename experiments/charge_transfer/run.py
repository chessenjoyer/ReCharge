"""Nested cell validation for a completed-charge model on independent datasets."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

from experiments.charge_transfer.extract import KEY, THERMAL
from soh.online.estimators import network_predictions
from soh.online.features import charge_history
from soh.online.selection import combine, metrics, select

TASKS = {"nasa": 633, "calce": 3911, "OCVdc_now": 518, "C1dc_100": 467, "kit": 767, "patrizi": 2400}
SEED = 42


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def design(block):
    cold = "temperature_start" not in block
    if cold:
        block = block.assign(**dict.fromkeys(THERMAL, 0.))
    x = charge_history(block)
    if cold:
        x = x.drop(columns=[c for c in x if any(k in c for k in ["temp", "heating", "cooling"])])
    x["local"] = np.maximum(x.q, x.q.rolling(3, min_periods=1).median() - .035)
    return x


def dataset(folder, task):
    signals = pd.read_csv(folder / f"{task}_x.csv.gz", float_precision="round_trip")
    blocks = []
    for cell, block in signals.groupby("cell", sort=True):
        if not block.row.is_monotonic_increasing:
            raise ValueError(f"Unordered charge history: {cell}")
        x = design(block)
        stop = max(1, len(x) // 2)
        pd.testing.assert_frame_equal(x.iloc[:stop], design(block.iloc[:stop]), check_exact=True)
        blocks.append(x.assign(cell=cell, row=block.row.to_numpy()))
    x = pd.concat(blocks).set_index(KEY, verify_integrity=True)
    y = pd.read_csv(folder / f"{task}_y.csv", float_precision="round_trip").set_index(KEY, verify_integrity=True).target
    if not y.index.isin(x.index).all() or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("Invalid pair, no rows removed")
    return x, y


def cells(obj):
    return obj.index.get_level_values("cell")


def fit_predict(x, y, train_cells, query_cells):
    if set(train_cells) & set(query_cells):
        raise ValueError("Training cells appear in query")
    target = y[cells(y).isin(train_cells)]
    train = x.loc[target.index]
    query = x[cells(x).isin(query_cells)]
    counts = cells(train).value_counts()
    w = 1 / counts.loc[cells(train)].to_numpy()
    w /= w.mean()
    preds = network_predictions(train, target.to_numpy(), query, w, SEED)
    preds["q"] = query.q.to_numpy()
    for name, reference in [("direct", None), ("anchor_cb", "anchor"), ("local_cb", "local")]:
        tree = CatBoostRegressor(depth=5, iterations=240, learning_rate=.055, l2_leaf_reg=6,
                                 random_seed=SEED, thread_count=2, allow_writing_files=False,
                                 border_count=64, verbose=False)
        offset = 0 if reference is None else train[reference].to_numpy()
        tree.fit(train, 100 * (target.to_numpy() - offset), sample_weight=w)
        baseline = 0 if reference is None else query[reference].to_numpy()
        preds[name] = baseline + tree.predict(query, thread_count=2) / 100
    return pd.DataFrame(preds, index=query.index)


def partitions(x, task):
    ids = sorted(set(cells(x)))
    if task == "kit":
        parts = {k: [] for k in ("train", "valid", "test")}
        for cell in ids:
            prefix = int(cell.split("-")[0][1:])
            parts[{0: "test", 4: "valid"}.get(prefix % 5, "train")].append(cell)
        if list(map(len, parts.values())) != [138, 45, 45]:
            raise ValueError("KIT split changed")
        return {"holdout": parts}
    return {t: {"train": [v for v in ids if v != t], "test": [t]} for t in ids}


def validate(x, y, task, folds):
    if task == "kit":
        f = folds["holdout"]
        yield "holdout", fit_predict(x, y, f["train"], f["valid"])
        return
    cache = {}
    for pair in combinations(folds, 2):
        train = [c for c in folds if c not in pair]
        cache[pair] = fit_predict(x, y, train, pair)
    for test, fold in folds.items():
        valid = []
        for val in fold["train"]:
            frame = cache[tuple(sorted([val, test]))]
            valid.append(frame[cells(frame) == val])
        yield test, pd.concat(valid)


def choose(pred, y):
    valid = pred[pred.index.isin(y.index)]
    target = y.loc[valid.index].to_numpy()
    plan = select(valid, target)
    names = ["direct", "anchor_cb", "local_cb"]
    plan["boosting"] = min(names, key=lambda k: metrics(valid[k].to_numpy() - target, target,
                                                    cells(valid).to_numpy())["rmse_pp"])
    return plan, valid.assign(target=target)


def freeze(folder, task, x, y, out):
    if (out / "lock.json").exists():
        raise FileExistsError(out / "lock.json")
    folds = partitions(x, task)
    records = []
    for test, pred in validate(x, y, task, folds):
        plan, oof = choose(pred, y)
        if set(cells(oof)) & set(folds[test]["test"]):
            raise ValueError("Test cell in validation")
        folds[test].update(plan)
        records.append(oof.assign(fold=test))
    pd.concat(records).to_csv(out / "validation.csv.gz", compression={"method": "gzip", "mtime": 0})
    body = dict(task=task, seed=SEED, folds=folds, features=list(x),
                validation_sha256=digest(out / "validation.csv.gz"), input_sha256=digest(folder / f"{task}_x.csv.gz"))
    with (out / "lock.json").open("x", encoding="utf-8") as file:
        json.dump(body, file, indent=2)
    print(task, "locked", len(folds), flush=True)


def predict(folder, task, x, y, out):
    plan = json.loads((out / "lock.json").read_text())
    if (plan["input_sha256"] != digest(folder / f"{task}_x.csv.gz") or list(x) != plan["features"]
            or plan["validation_sha256"] != digest(out / "validation.csv.gz") or plan["seed"] != SEED):
        raise ValueError("Frozen experiment inputs changed")
    predictions = []
    for fold in plan["folds"].values():
        train = fold["train"] + fold.get("valid", [])
        frame = fit_predict(x, y, train, fold["test"])
        predictions.append(frame.assign(network=frame[fold["network"]], boosting=frame[fold["boosting"]],
                                        ensemble=combine(frame, fold["weights"])))
    pd.concat(predictions, verify_integrity=True).to_csv(
        out / "predictions.csv.gz", compression={"method": "gzip", "mtime": 0})
    print(task, "predicted", flush=True)


def run(folder, task, stage):
    x, y = dataset(folder, task)
    out = folder / task
    out.mkdir(exist_ok=True)
    if stage in ("all", "validate"):
        freeze(folder, task, x, y, out)
    if stage in ("all", "predict"):
        predict(folder, task, x, y, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", required=True, type=Path)
    cli.add_argument("--tasks", nargs="*", default=list(TASKS))
    cli.add_argument("--stage", choices=("all", "validate", "predict"), default="all")
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=2):
        for name in args.tasks:
            print("starting", name, flush=True)
            run(args.folder, name, args.stage)
