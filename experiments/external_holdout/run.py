"""Independent evaluation on the BatteryPHM-ZJU release. Run validate, predict, score."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments.external_holdout import zju
from soh.online.estimators import estimate
from soh.online.selection import combine, metrics, select

GROUPS = ["CC", "RC", "DST"]
FOLD = {f"{g}_{i}": (i - 1) % 3 for g in GROUPS for i in range(1, 7)}
TEST = [f"{g}_{i}" for g in GROUPS for i in (7, 8)]
SEEDS = list(range(5))
SCORES = ["q", "anchor", "ridge", "catboost", "network", "blend"]
WINDOWS = {"all": 1, "from_second": 2}


def fingerprint():
    root = zju.ROOT.parents[1] / "soh/online"
    paths = [root / f"{name}.py" for name in ("charge", "features", "estimators", "selection")]
    paths.extend([Path(__file__), zju.ROOT / "zju.py", zju.ROOT / "sources.json"])
    return {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}


def development(data):
    x = zju.features(data, FOLD)
    y = zju.labels(data, FOLD)
    return x.loc[y.index], y.to_numpy()


def plan_for(oof, target):
    plan = select(oof, target)
    plan.update(source=zju.VERSION, training=FOLD, heldout=TEST, candidates=list(oof),
                seeds=SEEDS, windows=WINDOWS, files=fingerprint())
    return plan


def validate(data, out):
    if (out / "plan.json").exists():
        raise FileExistsError("Use a new directory for new validation")
    x, y = development(data)
    fold = x.index.get_level_values("cell").map(FOLD)
    blocks = []
    for split in range(3):
        m = fold == split
        blocks.append(estimate(x[~m], y[~m], x[m], seed=42))
        print(f"Validation {split}, {m.sum()} cycles", flush=True)
    oof = pd.concat(blocks).loc[x.index]
    plan = plan_for(oof, y)
    oof.assign(target=y).to_csv(out / "validation.csv")
    with (out / "plan.json").open("x", encoding="utf-8") as file:
        json.dump(plan, file, indent=2)
    print(plan["weights"], plan["validation"], flush=True)


def locked(out):
    table = pd.read_csv(out / "validation.csv", float_precision="round_trip")
    oof = table.set_index(zju.KEY, verify_integrity=True)
    y = oof.pop("target").to_numpy()
    if set(oof.index.get_level_values("cell")) != set(FOLD):
        raise ValueError("Wrong validation roster")
    saved = json.loads((out / "plan.json").read_bytes())
    if saved != plan_for(oof, y):
        raise ValueError("Plan differs from validation or source code changed")
    return saved


def predict(data, out):
    plan = locked(out)
    x, y = development(data)
    query = zju.features(data, TEST)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(x, y)
    cells = x.index.get_level_values("cell")
    w = 1 / cells.value_counts().loc[cells].to_numpy()
    frames = []
    for seed in SEEDS:
        table = estimate(x, y, query, seed)
        model = CatBoostRegressor(iterations=460, depth=6, learning_rate=.075, l2_leaf_reg=4,
                                  random_seed=seed, thread_count=2, allow_writing_files=False,
                                  loss_function="RMSE", verbose=False)
        model.fit(x, y * 100, sample_weight=w/w.mean())
        table["catboost"] = model.predict(query, thread_count=2)/100
        table["ridge"] = ridge.predict(query)
        table["q"] = query.q
        table["network"] = table[plan["network"]]
        table["blend"] = combine(table, plan["weights"])
        frames.append(table.assign(seed=seed))
        print(f"Predicted {len(query)} charges for seed {seed}", flush=True)
    pd.concat(frames).to_csv(out / "predictions.csv")
    digest = hashlib.sha256((out / "predictions.csv").read_bytes()).hexdigest()
    (out / "forecast.sha256").write_text(digest, encoding="utf-8")


def score(data, out):
    locked(out)
    path = out / "predictions.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != (out / "forecast.sha256").read_text().strip():
        raise ValueError("Prediction table changed")
    p = pd.read_csv(path, float_precision="round_trip")
    idx = pd.MultiIndex.from_product([SEEDS, TEST, zju.CYCLES], names=["seed", *zju.KEY])
    pd.testing.assert_index_equal(pd.MultiIndex.from_frame(p[["seed", *zju.KEY]]), idx)
    target = zju.labels(data, TEST)
    p = p.join(target, on=zju.KEY, how="left", validate="many_to_one")
    if p.target.count() != len(target)*len(SEEDS) or not np.isfinite(target).all() or min(target) <= 0:
        raise ValueError("Missing or invalid held-out labels")
    p.to_csv(out / "scored.csv", index=False)
    rows = []
    for window, start in WINDOWS.items():
        subset = p[p.target.notna() & (p.cycle >= start)]
        for (seed, cell), part in subset.groupby(["seed", "cell"]):
            y = part.target.to_numpy()
            for model in SCORES:
                values = metrics(part[model].to_numpy() - y, y, part.cell.to_numpy())
                rows.append(dict(window=window, group=cell.split("_")[0], cell=cell, seed=seed,
                                 cycles=len(y), model=model, **values))
    cells = pd.DataFrame(rows)
    cells.to_csv(out / "cells.csv", index=False)
    all_groups = pd.concat([cells, cells.assign(group="macro")])
    by_seed = all_groups.groupby(["window", "group", "model", "seed"]).agg(
        cells=("cell", "nunique"), cycles=("cycles", "sum"),
        rmse_pp=("rmse_pp", "mean"), mape_pct=("mape_pct", "mean"))
    by_seed.to_csv(out / "by_seed.csv")
    summary = by_seed.groupby(level=["window", "group", "model"]).median()
    summary.to_csv(out / "summary.csv")
    print(summary.round(5).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("download", "validate", "predict", "score", "all"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/zju"))
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with threadpool_limits(2):
        if args.stage == "download":
            zju.download(args.data)
        for action in (validate, predict, score):
            if args.stage in ("all", action.__name__):
                action(args.data, args.out)
