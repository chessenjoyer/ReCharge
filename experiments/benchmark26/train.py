"""Validate on held-out cells, freeze one epoch, then predict the unchanged XJTU test set."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from experiments.charge_pinn.run import charge_table, CHECKPOINTS
from experiments.charge_pinn.score import verify as verify_epoch
from experiments.xjtu_frontier import run_charge as ref
from soh.online.selection import metrics
from . import protocol


def fit(method, root, train, y, query, seed, epochs):
    if set(train.index.get_level_values("cell")) & set(query.index.get_level_values("cell")):
        raise ValueError("Overlapping cells")
    if method == "pgkan":
        from .pgkan import fit as pg
        preds, count = pg(root, train, y, query, seed, epochs)
    else:
        from .sequence import fit as sc
        preds, count = sc(method, train, y, query, seed, epochs)
    frame = pd.DataFrame(preds, index=query.index)
    if list(frame) != list(epochs) or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Invalid checkpoints")
    return frame, count


def sources(method):
    local = [Path(__file__), Path(__file__).with_name("pgkan.py" if method == "pgkan" else "sequence.py"),
             protocol.LOCK, Path(protocol.__file__)]
    return {f.name:protocol.digest(f) for f in local}


def validate(method, root, folder, x, y):
    ids = x.index.get_level_values("cell")
    folds = ids.map(ref.FOLDS)
    parts = []
    for fold in range(3):
        start = perf_counter()
        held = folds == fold
        pred, count = fit(method, root, x[~held], y[~held], x[held], 42, CHECKPOINTS)
        parts.append(pred)
        print(method, "fold", fold, len(pred), round(perf_counter()-start,1), "s", flush=True)
    oof = pd.concat(parts, verify_integrity=True).loc[x.index]
    scores = [dict(epoch=k, **metrics(oof[k].to_numpy()-y, y, ids)) for k in CHECKPOINTS]
    chosen = min(scores, key=lambda a:a["rmse_pp"])
    plan = dict(method=method, dev_seed=42, seeds=list(ref.SEEDS), validation=chosen, params=count,
                source=sources(method), features=list(x))
    oof.to_csv(folder/"validation.csv.gz")
    pd.DataFrame(scores).to_csv(folder/"epochs.csv",index=False)
    with (folder/"plan.json").open("x", encoding="utf-8") as file:
        json.dump(plan, file, indent=2)
    print("Selected", chosen, count, flush=True)


def run(args):
    protocol.verify()
    x = charge_table(args.data, ref.FOLDS)
    labels = ref.load_table(ref.REFERENCE/"validation.csv.gz")
    pd.testing.assert_index_equal(x.index.sort_values(), labels.index.sort_values())
    y = labels.loc[x.index, "target"].to_numpy()
    folder = args.out / args.method
    folder.mkdir(exist_ok=True, parents=True)
    if not (folder/"plan.json").exists():
        validate(args.method, args.sources, folder, x, y)
    plan = verify_epoch(folder)
    if plan["source"] != sources(args.method) or plan["features"] != list(x):
        raise ValueError("Inputs or model changed after validation")
    if args.validate_only:
        return
    query = charge_table(args.data, ref.TEST)
    epoch = plan["validation"]["epoch"]
    for seed in plan["seeds"]:
        path = folder / f"pred_{seed}.csv.gz"
        if path.exists():
            continue
        start = perf_counter()
        pred, _ = fit(args.method, args.sources, x, y, query, seed, [epoch])
        pred.rename(columns={epoch:"pred"}).to_csv(path)
        print(args.method, "seed", seed, round(perf_counter()-start,1), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("pgkan", "sc_pinn", "gru"))
    parser.add_argument("--data", type=Path, default=Path("Data/cache/frontier"))
    parser.add_argument("--sources", type=Path, default=Path("../artifacts/article_sources/upstream_pgkan"))
    parser.add_argument("--out", type=Path, default=Path("runs/benchmark26"))
    parser.add_argument("--validate-only", action="store_true")
    torch.set_num_threads(2)
    run(parser.parse_args())
