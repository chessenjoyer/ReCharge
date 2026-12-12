"""Lock both choices before opening held-out labels."""
import argparse
from itertools import combinations
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.online.selection import combine, metrics, select
from .fit import read
from .source import FOLDS, PLAN, TEST, ROOT, digest


def hashes():
    exp = ROOT.parent
    paths = [ROOT / k for k in ("fit.py", "source.py", "signals.py", "prepare.py", "lock.py",
                               "protocol.json", "sources.json")]
    paths += [exp / "charge_transfer" / "extract.py"]
    paths += [exp.parent / "soh" / "online" / k for k in ("estimators.py", "selection.py", "features.py")]
    return {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in paths}


def inputs_hash(data):
    files = ("training.csv", "dev.csv.gz", "test.csv.gz")
    value = hashlib.sha256()
    for name in files:
        body = (data / name).read_bytes()
        if name.endswith(".gz"):
            body = gzip.decompress(body)
        value.update(body.replace(b"\r\n", b"\n"))
    return value.hexdigest()


def select_mae(oof, target):
    """For fixed weight a, the optimum b is a weighted median. Check both grid neighbours."""
    ids = oof.index.get_level_values("cell")
    w = 1. / ids.value_counts().loc[ids].to_numpy() / ids.nunique()
    errors = {k: oof[k].to_numpy() - target for k in oof}
    nets = [k for k in errors if k.startswith("balance_") and k[8:].isdigit()]
    epoch = min(nets, key=lambda k: np.sum(w * np.abs(errors[k])))
    keep = [k for k in errors if k not in nets or k == epoch]
    best, weights = np.inf, {}
    for a, b, c in combinations(keep, 3):
        diff = errors[b] - errors[c]
        nz = diff != 0
        mass = w[nz] * abs(diff[nz])
        for i in range(101):
            base = i * errors[a] + (100-i) * errors[c]
            value = 0.
            if nz.any():
                roots = -base[nz] / diff[nz]
                order = np.argsort(roots)
                mid = np.searchsorted(np.cumsum(mass[order]), mass.sum() / 2)
                value = np.clip(roots[order[mid]], 0., 100-i)
            for j in sorted({int(np.floor(value)), int(np.ceil(value))}):
                err = np.sum(w * np.abs(base + j*diff))
                if err < best - 1e-12:
                    best = err
                    weights = {k: v / 100 for k, v in zip((a, b, c), (i, j, 100-i-j)) if v}
    return {"weights": weights, "network": epoch, "mae_pp": float(best)}


def selection(oof, y):
    ids = oof.index.get_level_values("cell")
    if set(ids) != set(FOLDS) or set(ids) & set(TEST):
        raise ValueError("Invalid validation roster")
    pool = oof[PLAN["models"]]
    result = select(pool, y)
    result["sensitivity"] = select_mae(pool, y)
    values = {k: metrics(oof[k].to_numpy() - y, y, ids) for k in oof}
    result["best_single"] = min(values, key=lambda k: values[k]["rmse_pp"])
    err = combine(oof, result["sensitivity"]["weights"]) - y
    values["blend_mae"] = metrics(err, y, ids)
    values["blend"] = result["validation"]
    result.update(scores=values, training=FOLDS, heldout=TEST, seeds=PLAN["seeds"], code=hashes())
    return result


def build(out):
    table = read(out / "validation.csv.gz")
    y = table.pop("target").to_numpy()
    return selection(table, y)


def locked(out, data=None):
    entry = json.loads((out / "plan.json").read_bytes())
    if data is not None and entry["inputs"] != inputs_hash(data):
        raise ValueError("Cached inputs changed")
    if entry["code"] != hashes() or digest(out / "validation.csv.gz") != entry["oof"]:
        raise ValueError("Validation or code changed")
    check = build(out)
    for k in ("weights", "network", "best_single", "training", "heldout", "seeds"):
        if check[k] != entry[k]:
            raise ValueError(f"Different selection: {k}")
    if check["sensitivity"]["weights"] != entry["sensitivity"]["weights"]:
        raise ValueError("Sensitivity weights changed")
    for model, vals in check["scores"].items():
        for k, v in vals.items():
            np.testing.assert_allclose(v, entry["scores"][model][k], atol=1e-9, rtol=0.)
    return entry


def save_predictions(table, out):
    if (out / "predictions.csv.gz").exists():
        raise FileExistsError("Held-out predictions already made")
    table.to_csv(out / "predictions.csv.gz")
    lock = {n: digest(out / n) for n in ("plan.json", "predictions.csv.gz")}
    (out / "sealed.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("runs/cx2"))
    cli.add_argument("--data", type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(2):
        entry = build(args.out)
    entry.update(inputs=inputs_hash(args.data), oof=digest(args.out / "validation.csv.gz"))
    with (args.out / "plan.json").open("x", encoding="utf-8") as file:
        json.dump(entry, file, indent=2)
    print(entry["weights"], entry["sensitivity"], entry["scores"])
