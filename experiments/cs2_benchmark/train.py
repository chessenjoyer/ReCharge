"""Train only on source cells. Epoch selection sees inner validation scores only."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from soh.online.selection import metrics
from .design import (CELLS, SEEDS, EPOCHS, METHODS, SEQUENCE, PHYSICS, ROOT, KEY, digest,
                     inputs, read_labels, split, outer, pair_indices)


def predictions(method, sources, train, y, query, seed, epochs):
    if set(train.index.get_level_values("cell")) & set(query.index.get_level_values("cell")):
        raise ValueError("Overlapping train and query")
    if method in ("liang","plain","zhang"):
        from experiments.xjtu_paper26.run import fit
        out, _ = fit(method, train, y, query, seed, epochs)
    elif method in ("gru", "sc_pinn"):
        from experiments.benchmark26.sequence import fit
        values, _ = fit(method, train, y, query, seed, epochs)
        out = pd.DataFrame(values, index=query.index)
    elif method in PHYSICS:
        from .physical import fit
        out = fit(method, sources, train, y, query, seed, epochs)
    else:
        from .trees import fit
        out = fit(method, train, y, query, seed)
    if not out.index.equals(query.index) or not np.isfinite(out.to_numpy()).all():
        raise ValueError(f"{method} returned invalid predictions")
    if method in (*PHYSICS, *SEQUENCE) and list(out) != list(epochs):
        raise ValueError("Missing epoch")
    return out


def epoch_for(frame, y):
    ids = y.index.get_level_values("cell")
    if ids.nunique()!=3 or not frame.index.equals(y.index):
        raise ValueError("Epoch selection requires three distinct validation cells")
    return min(EPOCHS, key=lambda e: metrics(frame[e].to_numpy()-y.to_numpy(),
                                            y.to_numpy(), ids)["rmse_pp"])


def inner(split_predictions, held, dev):
    # For each inner validation cell v, its model saw neither v nor the outer cell.
    if held in dev.index.get_level_values("cell"):
        raise ValueError("Test labels in validation set")
    parts = []
    for valid in outer(held):
        excluded = tuple(sorted([held,valid]))
        part = split_predictions[excluded]
        parts.append(part.loc[[valid]])
    return pd.concat(parts, verify_integrity=True).loc[dev.index]


def save(frame, path):
    frame.to_csv(path, compression={"method":"gzip","mtime":0}, lineterminator="\n")


def run(method, data, sources, root):
    name = root / method
    name.mkdir(parents=True, exist_ok=True)
    signals = data/"calce_x.csv.gz"
    labels = data/"calce_y.csv"
    x = inputs(signals)
    neural = method in (*PHYSICS,*SEQUENCE)
    files = [Path(__file__), ROOT/"design.py", ROOT/"protocol.json"]
    if method in PHYSICS:
        files.append(ROOT/"physical.py")
    elif not neural:
        files.append(ROOT/"trees.py")
    identity = dict(method=method, signals=digest(signals), labels=digest(labels),
                    source={p.name:digest(p) for p in files}, features=list(x), seeds=SEEDS)
    ident = json.dumps(identity,indent=2)
    lock = name/"source.json"
    if lock.exists() and lock.read_text() != ident:
        raise ValueError("Use an empty output folder after changing model or data")
    lock.write_text(ident, encoding="utf-8")
    print(method,torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)
    start = perf_counter()
    parts, folds = {}, []
    for excluded in combinations(CELLS, 2):
        fit_cells = [cell for cell in CELLS if cell not in excluded]
        train, target, query = split(x, read_labels(labels, fit_cells), fit_cells, excluded)
        path = name/("validation_"+"_".join(c[-2:] for c in excluded)+".csv.gz")
        if not path.exists():
            save(predictions(method, sources, train, target, query, 42, EPOCHS), path)
        frame = pd.read_csv(path, float_precision="round_trip").set_index(KEY, verify_integrity=True)
        if neural:
            frame.columns = frame.columns.astype(int)
        pd.testing.assert_index_equal(query.index, frame.index)
        parts[excluded] = frame
        folds.append(dict(excluded=excluded,train=fit_cells,rows=len(train),
                          pairs=len(pair_indices(train.index))//2,sha256=digest(path)))
        print("inner",excluded,round(perf_counter()-start,1),flush=True)
    plans = {}
    for held in CELLS:
        y = read_labels(labels, outer(held))
        frame = inner(parts, held, y)
        epoch = epoch_for(frame,y) if neural else None
        plans[held] = dict(epoch=epoch, train=outer(held), rows=len(y),
                           pairs=len(pair_indices(y.index))//2)
    plan = json.dumps(dict(folds=folds, outer=plans), indent=2)
    plan_file = name/"plan.json"
    if plan_file.exists() and plan_file.read_text() != plan:
        raise ValueError("Validation plan changed")
    plan_file.write_text(plan,encoding="utf-8")
    print(method, "locked", [p["epoch"] for p in plans.values()], flush=True)
    for held in CELLS:
        dev = outer(held)
        train, target, query = split(x, read_labels(labels,dev), dev, [held])
        epoch = plans[held]["epoch"]
        path = name/(held+".csv.gz")
        if path.exists():
            continue
        forecasts = []
        for seed in SEEDS:
            checkpoints = sorted({epoch,130}) if method=="zhang" else [epoch]
            out = predictions(method, sources, train, target, query, seed, checkpoints)
            if neural:
                out = out.rename(columns={epoch:method})
                if method=="zhang":
                    out["zhang130"] = out[method if epoch==130 else 130]
                    out = out[[method,"zhang130"]]
            forecasts.append(out.assign(seed=seed))
        save(pd.concat(forecasts), path)
        print(method, held, round(perf_counter()-start,1), flush=True)
    hashes = {p.name:digest(p) for p in sorted(name.glob("*")) if p.name!="seal.json"}
    (name/"seal.json").write_text(json.dumps(hashes,indent=2),encoding="utf-8")
    print(method, "complete", round(perf_counter()-start,1),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("method", choices=METHODS)
    cli.add_argument("--data",type=Path,default=Path("runs/cs2_data"))
    cli.add_argument("--sources",type=Path,default=Path("../artifacts/article_sources"))
    cli.add_argument("--out",type=Path,default=Path("runs/cs2"))
    args=cli.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    with threadpool_limits(2):
        run(args.method,args.data,args.sources,args.out)
