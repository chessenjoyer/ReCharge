"""Three TabPFN-winning Peng rows with train-only cached attention and isolation checks."""
import argparse
import hashlib
import os
from pathlib import Path
import time

os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import torch
from tabpfn import TabPFNRegressor
from threadpoolctl import threadpool_limits

from soh.constants import TABPFN_V3_CHECKPOINT, TABPFN_V3_SHA256
from soh.peng.data import (article_archive, author_api, build_features, cell_rows, read_cells,
                           source_bounds, split_paths, targets, training_context)


def predict_isolated(model, queries):
    """Never put two test rows into one inference call."""
    pred = []
    for i, row in enumerate(queries):
        pred.append(float(model.predict(row[None, :])[0]))
        if (i+1) % 100 == 0:
            print(i+1, "of", len(queries), flush=True)
    return pred


def run(sources, output, device, unit, seeds):
    path = sources / "peng_srl_soh"
    checkpoint = sources / "tabpfn_v3" / TABPFN_V3_CHECKPOINT
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != TABPFN_V3_SHA256:
        raise ValueError("Unexpected checkpoint")
    api = author_api(path)
    roster, ref = article_archive(path)
    output.mkdir(exist_ok=True, parents=True)
    for group, view in (("XJTU-RW", "raw"), ("XJTU-3C", "raw"), ("XJTU-satellite", "history")):
        if unit and group != unit:
            continue
        if ref[group]["peng_best_model"] != "TabPFN "+view:
            raise ValueError("Published configuration changed")
        split = roster[group]
        paths = split_paths(sources / "wang_pinn4soh_full/data", "XJTU", None, split, api)
        train, test = (read_cells(part, split, api) for part in paths)
        if {c.cell_id for c in train} & {c.cell_id for c in test}:
            raise ValueError("Cell overlap")
        bounds = source_bounds(train)
        x, z = [build_features(c, *bounds, [view], api, age_last=False)[view] for c in (train, test)]
        y = targets(train, 2.)
        ids, indices = cell_rows(test)
        for seed in seeds:
            out = output / f"{group}_{seed}.csv.gz"
            if out.exists():
                continue
            ix, _ = training_context(api, y, seed)
            model = TabPFNRegressor(model_path=checkpoint, random_state=seed, n_estimators=2,
                                    device=device, fit_mode="fit_with_cache", ignore_pretraining_limits=True)
            model.fit(x[ix], y[ix])
            start = time.perf_counter()
            pred = predict_isolated(model, z)
            if not np.isfinite(pred).all():
                raise ValueError("Invalid prediction")
            pd.DataFrame(dict(cell=ids, original_row=indices, pred=pred)).to_csv(out, index=False)
            print(group, seed, len(pred), round(time.perf_counter()-start,1), flush=True)
            del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/isolated_tabpfn"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--unit", choices=["XJTU-RW", "XJTU-3C", "XJTU-satellite"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    args = parser.parse_args()
    torch.set_num_threads(3)
    with threadpool_limits(3):
        run(args.sources.resolve(), args.out, args.device, args.unit, args.seeds)
