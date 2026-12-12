"""Validate and align saved predictions before selection or scoring."""
import json
from itertools import combinations

import numpy as np
import pandas as pd

from .design import (CELLS, COMPONENTS, EPOCHS, KEY, METHODS, PHYSICS, ROOT, SEEDS,
                     SEQUENCE, digest, outer, pair_indices)
from .train import epoch_for, inner

CONTROLS = ("q", "eta_q", "ridge", "direct")
COUNTS = dict(zip(CELLS, (886, 976, 1043, 1032)))
NEURAL = (*SEQUENCE, *PHYSICS)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def filename(pair):
    return "validation_" + "_".join(c[-2:] for c in pair) + ".csv.gz"


def release_hashes(fits, folder):
    repo = ROOT.parents[1]
    paths = [
        "soh/online/features.py", "soh/online/estimators.py", "soh/online/selection.py",
        "soh/peng/charge_attention.py", "experiments/charge_transfer/run.py",
        "experiments/charge_transfer/prepare.py", "experiments/charge_transfer/extract.py",
        "experiments/xjtu_paper26/run.py", "experiments/xjtu_paper26/models.py",
        "experiments/charge_pinn/authors.py", "experiments/charge_pinn/yohannes.py",
        "experiments/benchmark26/pgkan.py", "experiments/benchmark26/sequence.py",
    ]
    return {
        "dependencies": {name: digest(repo / name) for name in paths},
        "fits": {m: digest(fits / m / "seal.json") for m in METHODS},
        "tables": {p.name: digest(p) for p in sorted(folder.glob("*.csv"))},
        "choices": digest(folder / "choices.json"),
    }


def verify(fits):
    """Check all six inner fits, four outer fits and the common feature definition."""
    shared = None
    for method in METHODS:
        root = fits / method
        required = {"source.json", "plan.json", *(c + ".csv.gz" for c in CELLS),
                    *(filename(pair) for pair in combinations(CELLS, 2))}
        seal = read(root / "seal.json")
        if set(seal) != required or any(digest(root / f) != h for f, h in seal.items()):
            raise ValueError(f"{method}: missing or changed fit")
        source = read(root / "source.json")
        if source["method"] != method or source["seeds"] != list(SEEDS):
            raise ValueError(f"{method}: unexpected method or seeds")
        if any(digest(ROOT / f) != h for f, h in source["source"].items()):
            raise ValueError(f"{method}: training source changed")
        identity = [source[k] for k in ("signals", "labels", "features")]
        if shared is None:
            shared = identity
        if identity != shared or len(source["features"]) != 72:
            raise ValueError("Inconsistent inputs")
        plan = read(root / "plan.json")
        for pair, fold in zip(combinations(CELLS, 2), plan["folds"], strict=True):
            if (fold["excluded"] != list(pair) or fold["train"] != sorted(set(CELLS)-set(pair))
                    or fold["sha256"] != seal[filename(pair)]):
                raise ValueError("Invalid inner split")
        for cell in CELLS:
            if plan["outer"][cell]["train"] != list(outer(cell)):
                raise ValueError("Invalid outer split")
    return shared


def load(path, method, cells, test):
    frame = pd.read_csv(path, float_precision="round_trip")
    keys = KEY + (["seed"] if test else [])
    out = frame.set_index(keys, verify_integrity=True)
    order = [(c, i) for c in cells for i in range(COUNTS[c])]
    if test:
        order = [(*key, seed) for seed in SEEDS for key in order]
    pd.testing.assert_index_equal(out.index, pd.MultiIndex.from_tuples(order, names=keys))
    if method in NEURAL:
        if test:
            expected = {method, "zhang130"} if method == "zhang" else {method}
        else:
            out.columns = out.columns.astype(int)
            expected = set(EPOCHS)
    else:
        expected = set(COMPONENTS)
        if method == "base":
            expected.update(CONTROLS)
    if set(out) != expected or not np.isfinite(out.to_numpy()).all():
        raise ValueError(f"{path}: unexpected columns or invalid values")
    return out.add_prefix("pair_") if method == "paired" else out


def development(fits, held, y):
    if set(y.index.get_level_values("cell")) != set(outer(held)):
        raise ValueError("Expected development cells only")
    frames, epochs = [], {}
    for method in METHODS:
        root = fits / method
        plan = read(root / "plan.json")
        parts = {}
        for pair in combinations(CELLS, 2):
            if held not in pair:
                continue
            parts[pair] = load(root / filename(pair), method, pair, test=False)
        valid = inner(parts, held, y)
        fold = plan["outer"][held]
        if fold["rows"] != len(y) or fold["pairs"] != len(pair_indices(y.index))//2:
            raise ValueError("Incorrect training counts")
        if method in NEURAL:
            epoch = epoch_for(valid, y)
            if epoch != fold["epoch"]:
                raise ValueError("Epoch disagrees with inner scores")
            epochs[method] = epoch
            frames.append(valid[epoch].rename(method))
            if method == "zhang":
                frames.append(valid[130].rename("zhang130"))
        else:
            frames.append(valid)
    return pd.concat(frames, axis=1, verify_integrity=True), epochs


def external(fits, held):
    frames = [load(fits / m / (held + ".csv.gz"), m, [held], test=True) for m in METHODS]
    return pd.concat(frames, axis=1, verify_integrity=True)
