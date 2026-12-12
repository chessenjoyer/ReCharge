"""Refit the existing estimator on the same pair endpoints as the physics networks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.xjtu_frontier import run_charge as trial
from soh.online.estimators import estimate
from soh.online.selection import select


def endpoints(x, mapping):
    cells = x.index.get_level_values("cell")
    rows = x.index.get_level_values("original_row")
    raw = mapping.loc[x.index, "raw"]
    left = np.flatnonzero((cells[1:] == cells[:-1]) & (np.diff(rows) == 1) & (np.diff(raw) == 1))
    return np.column_stack([left, left+1]).ravel()


def fit(data, out):
    if (out/"pair_plan.json").exists():
        raise FileExistsError("Use a new folder for training")
    out.mkdir(exist_ok=True, parents=True)
    mapping = trial.load_table(trial.RESULTS/"alignment.csv.gz")
    x = trial.features(data, trial.FOLDS)
    y = trial.load_table(trial.REFERENCE/"validation.csv.gz").loc[x.index, "target"].to_numpy()
    fold = x.index.get_level_values("cell").map(trial.FOLDS)
    parts = []
    sizes = []
    for f in sorted(set(fold)):
        ids = np.flatnonzero(fold != f)
        fit_idx = ids[endpoints(x.iloc[ids], mapping)]
        sizes.append(len(fit_idx)//2)
        parts.append(estimate(x.iloc[fit_idx], y[fit_idx], x[fold==f], 42))
        print("fold", f, sizes[-1], flush=True)
    oof = pd.concat(parts, verify_integrity=True).loc[x.index]
    oof.to_csv(out/"pair_oof.csv.gz")
    plan = select(oof, y)
    ids = endpoints(x, mapping)
    if sizes != [10465, 10156, 9923] or len(ids) != 30544 or len(np.unique(ids)) != 17341:
        raise ValueError("Pairs do not match the physics models")
    plan.update(pairs_per_fold=sizes, pairs=len(ids)//2, unique_rows=len(np.unique(ids)),
                ids_sha256=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
                seeds=list(trial.SEEDS), code=trial.fingerprint())
    with (out/"pair_plan.json").open("x", encoding="utf-8") as file:
        json.dump(plan, file, indent=2)
    print("Fixed on validation",plan["weights"],plan["validation"],flush=True)
    test = trial.features(data, trial.TEST)
    for seed in trial.SEEDS:
        predictions = estimate(x.iloc[ids], y[ids], test, seed)
        predictions[list(plan["weights"])].to_csv(out/f"pair_{seed}.csv.gz")
        print("seed", seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Data/cache/frontier"))
    parser.add_argument("--out", type=Path, default=Path("runs/online_challenge"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        fit(args.data, args.out)
