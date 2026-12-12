"""Fixed cross-cell folds and feature construction, independent of capacity labels."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.charge_transfer.run import design

ROOT = Path(__file__).parent
CELLS = ("CS2_35", "CS2_36", "CS2_37", "CS2_38")
KEY = ["cell", "original_row"]
SEEDS = (0, 1, 2, 3, 4)
EPOCHS = tuple(range(10,201,10))
SEQUENCE = ("liang","plain","zhang","gru","sc_pinn")
PHYSICS = ("wang","liu","pgkan","yohannes")
METHODS = (*SEQUENCE, *PHYSICS, "base", "paired")
COMPONENTS = ("balance_rmse","cyclic_rmse","balance_60","balance_120","balance_240")


def digest(path):
    data = path.read_bytes()
    if path.suffix in {".csv", ".py", ".json"}:
        data = data.replace(b"\r\n", b"\n")
    return sha256(data).hexdigest()


def inputs(path):
    raw = pd.read_csv(path, float_precision="round_trip")
    if set(raw.cell) != set(CELLS) or "target" in raw or len(raw) != 3937:
        raise ValueError("Unexpected CS2 charge logs")
    blocks = []
    for cell, frame in raw.groupby("cell"):
        np.testing.assert_array_equal(frame.row, np.arange(len(frame)))
        x = design(frame).drop(columns="local")
        for n in (1, 11, len(frame)//2):
            pd.testing.assert_frame_equal(x.iloc[:n], design(frame.iloc[:n]).drop(columns="local"),
                                          check_exact=True)
        age = x.pop("age")
        x["age"] = age
        blocks.append(x.assign(cell=cell, original_row=frame.row.to_numpy()))
    table = pd.concat(blocks).set_index(KEY, verify_integrity=True)
    if table.shape != (3937,72) or not np.isfinite(table.to_numpy()).all():
        raise ValueError("Invalid features")
    return table


def read_labels(path, cells=CELLS):
    df = pd.read_csv(path, float_precision="round_trip").rename(columns={"row":"original_row"})
    y = df.loc[df.cell.isin(cells)].set_index(KEY, verify_integrity=True).target.sort_index()
    if set(y.index.get_level_values("cell")) != set(cells) or not np.isfinite(y).all() or (y<=0).any():
        raise ValueError("Invalid reference discharge")
    return y


def pair_indices(index):
    ids, row = (index.get_level_values(k).to_numpy() for k in KEY)
    starts = np.flatnonzero((ids[:-1] == ids[1:]) & (np.diff(row)==1))
    return np.column_stack([starts, starts+1]).ravel()


def split(x, y, training, queries):
    if set(training) & set(queries) or set(training) | set(queries) != set(CELLS):
        raise ValueError("Invalid cell split")
    yy = y[y.index.get_level_values("cell").isin(training)]
    train = x.loc[yy.index]
    query = x[x.index.get_level_values("cell").isin(queries)]
    if not train.index.is_monotonic_increasing or not query.index.is_monotonic_increasing:
        raise ValueError("Invalid order")
    return train, yy.to_numpy(), query


def outer(held):
    return tuple(c for c in CELLS if c != held)


def oof(frame, held, y):
    dev = y[y.index.get_level_values("cell") != held]
    subset = frame.loc[dev.index]
    if set(subset.index.get_level_values("cell")) != set(outer(held)):
        raise ValueError("Wrong validation cells")
    return subset, dev
