"""One model for all XJTU cells. Select on development before scoring the held-out cells."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from soh.online.charge import extract_archive
from soh.online.estimators import estimate
from soh.online.features import charge_history
from soh.online.selection import combine, metrics, select

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "charge_results"
REFERENCE = HERE.parent / "xjtu_balance/results"
TEST_LABELS = HERE.parent / "xjtu_transfer_boost/results/test.csv.gz"
ROSTER = json.loads((REFERENCE / "plan.json").read_bytes())["roster"]
FOLDS = {c: f for mode in ROSTER.values() for c, f in mode["development"].items()}
TEST = [c for mode in ROSTER.values() for c in mode["test"]]
SEEDS = range(5)
KEY = ["cell", "original_row"]


def load_table(path):
    return pd.read_csv(path, float_precision="round_trip").set_index(KEY, verify_integrity=True)


def fingerprint():
    root = HERE.parents[1] / "soh/online"
    paths = [*sorted(root.glob("*.py")), Path(__file__)]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def features(data, cells):
    mapping = pd.read_csv(RESULTS / "alignment.csv.gz")
    parts = []
    for c in cells:
        raw = pd.read_csv(data / (c + ".csv.gz"))
        raw["available"] = raw.q.notna().astype(float)
        raw = raw.ffill().fillna(0.)
        x = charge_history(raw)
        for k in (1, 5, 11, 51, len(x)//2, len(x)-1):
            np.testing.assert_allclose(x.iloc[:k], charge_history(raw.iloc[:k]), atol=1e-12, rtol=0)
        m = mapping.loc[mapping.cell == c]
        if m.empty or not np.all(np.diff(m.raw) > 0) or m.raw.min() < 0:
            raise ValueError(f"Invalid record mapping for {c}")
        part = x.iloc[m.raw].copy()
        part.index = pd.MultiIndex.from_frame(m[KEY])
        parts.append(part)
    return pd.concat(parts, verify_integrity=True)


def plan_for(oof):
    ref = load_table(REFERENCE / "validation.csv.gz")
    pd.testing.assert_index_equal(oof.index.sort_values(), ref.index.sort_values())
    ref = ref.loc[oof.index]
    np.testing.assert_array_equal(ref.fold, ref.index.get_level_values("cell").map(FOLDS))
    plan = select(oof, ref.target.to_numpy())
    plan.update(source=fingerprint(), candidates=list(oof), seeds=list(SEEDS))
    return plan


def validate(data, out):
    if (out / "plan.json").exists():
        raise FileExistsError("Use an empty output directory for a new training run")
    x = features(data, FOLDS)
    target = load_table(REFERENCE / "validation.csv.gz").loc[x.index, "target"].to_numpy()
    fold = x.index.get_level_values("cell").map(FOLDS)
    parts = []
    for f in sorted(set(fold)):
        m = fold == f
        parts.append(estimate(x[~m], target[~m], x[m], seed=42))
        print("Validation fold", f, int(m.sum()), flush=True)
    oof = pd.concat(parts).loc[x.index]
    plan = plan_for(oof)
    oof.to_csv(out / "validation.csv.gz")
    with (out / "plan.json").open("x", encoding="utf-8") as file:
        json.dump(plan, file, indent=2)
    print(plan["weights"], plan["validation"], flush=True)


def check_plan(out):
    published = json.loads((out / "plan.json").read_bytes())
    replay = plan_for(load_table(out / "validation.csv.gz"))
    for name in ("weights", "network", "candidates", "seeds"):
        if published[name] != replay[name]:
            raise ValueError(f"Validation plan mismatch: {name}")
    for key, value in replay["validation"].items():
        np.testing.assert_allclose(value, published["validation"][key], atol=1.e-10, rtol=0)
    return published


def predict(data, out):
    plan = check_plan(out)
    if plan["source"] != fingerprint():
        raise ValueError("Source changed after validation")
    x = features(data, FOLDS)
    y = load_table(REFERENCE / "validation.csv.gz").loc[x.index, "target"].to_numpy()
    query = features(data, TEST)
    for seed in SEEDS:
        pred = estimate(x, y, query, seed)
        cols = list(dict.fromkeys([plan["network"], *plan["weights"]]))
        pred[cols].to_csv(out / f"pred_{seed}.csv.gz")
        print("Predicted", seed, flush=True)


def evaluate(source, out):
    plan = check_plan(source)
    forecasts = []
    expected = list(dict.fromkeys([plan["network"], *plan["weights"]]))
    for seed in SEEDS:
        table = load_table(source / f"pred_{seed}.csv.gz")
        if list(table) != expected or not np.isfinite(table.to_numpy()).all():
            raise ValueError("Unexpected columns or non-finite forecast")
        forecasts.append(table)
    labels = load_table(TEST_LABELS)
    if set(labels.index.get_level_values("cell")) != set(TEST) or set(FOLDS).intersection(TEST):
        raise ValueError("Unexpected evaluation cells")
    records = []
    for seed, table in enumerate(forecasts):
        pd.testing.assert_index_equal(table.index.sort_values(), labels.index.sort_values())
        aligned = labels.loc[table.index]
        pred = combine(table, plan["weights"])
        net = table[plan["network"]].to_numpy()
        for cell, ix in table.groupby(level="cell").indices.items():
            y = aligned.target.to_numpy()[ix]
            group = aligned.group.iloc[ix[0]]
            row = dict(group=group, cell=cell, seed=seed, n=len(ix))
            for method, p in (("network", net), ("blend", pred)):
                v = metrics(p[ix] - y, y, np.repeat(cell, len(ix)))
                row.update({method+"_"+k: val for k, val in v.items()})
            records.append(row)
    frame = pd.DataFrame(records)
    scores = frame.drop(columns=["cell","n"]).groupby(["group","seed"]).mean()
    mean = scores.groupby(level="group").median().loc[list(ROSTER)]
    mean.loc["macro"] = mean.mean()
    frame.to_csv(out / "cells.csv", index=False)
    mean.to_csv(out / "summary.csv")
    print(mean.round(6).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "validate", "predict", "score", "replay"))
    parser.add_argument("--data", type=Path, default=Path("Data/cache/frontier"))
    parser.add_argument("--out", type=Path, default=Path("runs/frontier"))
    parser.add_argument("--archive", type=Path)
    p = parser.parse_args()
    p.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    with threadpool_limits(3):
        if p.stage == "extract":
            if not p.archive:
                parser.error("--archive is required")
            extract_archive(p.archive, [*FOLDS, *TEST], p.data)
        elif p.stage == "validate":
            validate(p.data, p.out)
        elif p.stage == "predict":
            predict(p.data, p.out)
        else:
            evaluate(RESULTS if p.stage == "replay" else p.out, p.out)


if __name__ == "__main__":
    main()
