"""Fit the published physics networks on an identical XJTU charge input."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from experiments.xjtu_frontier import run_charge as ref
from soh.online.selection import metrics
from .authors import AUTHORS, BATCH_SIZE, EPOCHS, fit, load_author


CHECKPOINTS = tuple(range(10, EPOCHS + 1, 10))
DEV_SEED = 42


def charge_table(data, cells):
    features = ref.features(data, cells)
    age = features.pop("age")
    features["age"] = age
    if features.shape[1] != 92 or not np.isfinite(features.to_numpy()).all():
        raise ValueError(f"Unexpected features: {features.shape}")
    return features


def training_arrays(train, query):
    ids = train.index.get_level_values("cell")
    if set(ids).intersection(query.index.get_level_values("cell")):
        raise ValueError("Overlapping train and query cells")
    if not train.columns.equals(query.columns) or train.columns[-1] != "age":
        raise ValueError("The time coordinate must be last")
    mapping = ref.load_table(ref.RESULTS / "alignment.csv.gz").loc[train.index]
    adjacent = (ids[1:] == ids[:-1]) & (np.diff(mapping.raw) == 1)
    adjacent &= np.diff(train.index.get_level_values("original_row")) == 1
    left = np.flatnonzero(adjacent)
    scaler = MinMaxScaler(feature_range=(-1, 1), clip=True)
    x = scaler.fit_transform(train)
    q = scaler.transform(query)
    return x, left, q


def model_sources(root, name, width):
    cls, hashes = load_author(root, name, width)
    for path in (Path(__file__), Path(__file__).with_name("authors.py"), ref.RESULTS / "alignment.csv.gz"):
        hashes[path.name] = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return cls, {**hashes, **ref.fingerprint()}


def validate(train, target, cls, hashes, folder, seeds):
    if (folder / "plan.json").exists():
        raise FileExistsError("Use an empty output folder for validation")
    folds = train.index.get_level_values("cell").map(ref.FOLDS)
    if set(folds) != {0, 1, 2}:
        raise ValueError(f"Expected three folds, received {set(folds)}")
    outputs = []
    details = []
    for fold in sorted(set(folds)):
        clock = perf_counter()
        held = folds == fold
        x, left, q = training_arrays(train[~held], train[held])
        forecast, params = fit(cls, x, target[~held], left, q, DEV_SEED, EPOCHS, CHECKPOINTS)
        outputs.append(pd.DataFrame(forecast, index=train[held].index))
        details.append(dict(fold=int(fold), training_rows=len(x), pairs=len(left), query_rows=len(q)))
        print(details[-1], round(perf_counter()-clock, 1), "s", flush=True)
    oof = pd.concat(outputs, verify_integrity=True).loc[train.index]
    if not np.isfinite(oof.to_numpy()).all():
        raise ValueError("Invalid validation predictions")
    cells = train.index.get_level_values("cell")
    scores = [{"epoch": e, **metrics(oof[e].to_numpy()-target, target, cells)} for e in CHECKPOINTS]
    best = min(scores, key=lambda row: row["rmse_pp"])
    plan = dict(validation=best, dev_seed=DEV_SEED, seeds=list(seeds), params=params,
                batch_size=BATCH_SIZE, folds=details, source=hashes, features=list(train))
    oof.to_csv(folder / "validation.csv.gz")
    pd.DataFrame(scores).to_csv(folder / "epochs.csv", index=False)
    with (folder / "plan.json").open("x", encoding="utf-8") as file:
        json.dump(plan, file, indent=2)
    print("Selected", best, flush=True)


def predict(train, target, cls, hashes, folder, data):
    plan = json.loads((folder / "plan.json").read_bytes())
    if hashes != plan["source"] or plan["features"] != list(train):
        raise ValueError("Source or features changed after validation")
    query = charge_table(data, ref.TEST)
    x, left, q = training_arrays(train, query)
    epoch = plan["validation"]["epoch"]
    for seed in plan["seeds"]:
        path = folder / f"pred_{seed}.csv.gz"
        if path.exists():
            continue
        clock = perf_counter()
        forecast, _ = fit(cls, x, target, left, q, seed, epoch, {epoch})
        if not np.isfinite(forecast[epoch]).all():
            raise ValueError("Invalid test predictions")
        pd.DataFrame({"pred": forecast[epoch]}, index=query.index).to_csv(path)
        print("Seed", seed, len(left), "pairs", round(perf_counter()-clock, 1), "s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=AUTHORS)
    parser.add_argument("--stage", choices=("validate", "predict", "both"), default="both")
    parser.add_argument("--seeds", type=int, default=5, choices=(1, 5))
    parser.add_argument("--sources", type=Path, default=Path("../artifacts/article_sources"))
    parser.add_argument("--data", type=Path, default=Path("../output/online_frontier/check_data"))
    parser.add_argument("--out", type=Path, default=Path("../output/charge_pinn"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    folder = args.out / args.method
    folder.mkdir(exist_ok=True, parents=True)
    train = charge_table(args.data, ref.FOLDS)
    reference = ref.load_table(ref.REFERENCE / "validation.csv.gz")
    pd.testing.assert_index_equal(reference.index.sort_values(), train.index.sort_values())
    target = reference.loc[train.index, "target"].to_numpy()
    cls, hashes = model_sources(args.sources, args.method, train.shape[1])
    print(args.method, train.shape, "CUDA", torch.cuda.is_available(), flush=True)
    if args.stage in ("validate", "both"):
        validate(train, target, cls, hashes, folder, range(args.seeds))
    if args.stage in ("predict", "both"):
        predict(train, target, cls, hashes, folder, args.data)


if __name__ == "__main__":
    main()
