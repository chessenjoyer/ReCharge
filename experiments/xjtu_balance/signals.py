"""Join the charge trace to Wang in time order; never read discharge measurements."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.xjtu_stream.run import COLUMNS

SIGNATURE = ["cvi_s", "cvi_mean", "cvi_std", "cc_s", "cc_mean", "cc_std"]
INDEX = [13, 8, 9, 5, 0, 1]
TOL = np.tile([1e-5, 1e-8, 1e-8], 2)
EXTRACT = Path(__file__).resolve().parents[1] / "xjtu_partial_charge"


def paired_rows(x, keys):
    """Match and consume the first available charge. The order cannot be revised."""
    stream = enumerate(keys)
    for row in x:
        for i, key in stream:
            if (np.abs(row[INDEX] - key) <= TOL).all():
                yield i
                break
        else:
            raise ValueError("No matching charge signature")


def measured(cache, cell, x):
    meta = json.loads((cache / (cell + ".json")).read_bytes())
    version = hashlib.sha256((EXTRACT / "extract.py").read_bytes() + (EXTRACT / "read_mat.py").read_bytes())
    if meta["code_sha256"] != version.hexdigest():
        raise ValueError("Extract charge traces again with the pinned reader")
    trace = pd.read_csv(cache / (cell + ".csv.gz"), usecols=SIGNATURE + ["charge_ah", "stage_s"])
    ids = list(paired_rows(x, trace[SIGNATURE].to_numpy()))
    with np.load(cache / (cell + ".npz"), allow_pickle=False) as arrays:
        full = arrays["windows"][ids, -1].astype(float)
    q = trace.charge_ah.to_numpy()[ids]
    valid = np.isfinite(full).all(axis=1) & np.isfinite(q)
    return full, q, valid


def design(x, rows, full, q, valid):
    """All moving summaries reset for every battery. Charge starts at q=0."""
    if not valid.all():
        q = pd.Series(np.where(valid, q, np.nan)).ffill().fillna(1.8).to_numpy()
        full = pd.DataFrame(np.where(valid[:, None], full, np.nan)).ffill().fillna(0.).to_numpy()
    v = full[:, :12]
    age = (rows - rows[0]) / 500.
    current = 3600 * x[:, 4] / np.maximum(x[:, 5], 1)
    raw = pd.DataFrame(np.column_stack((q, x[:, [0, 4, 5, 8, 9, 12, 13]], current,
                                        v[:, [0, 2, 5, 8]], full[:, -2])))
    fast = raw.ewm(span=5, adjust=False).mean()
    slow = raw.ewm(span=31, adjust=False).mean()
    variation = raw.diff().abs().fillna(0.).ewm(span=15, adjust=False).mean()
    initial = raw.expanding().mean().to_numpy()[np.minimum(np.arange(len(x)), 7)]
    hist = pd.Series(q).rolling(9, min_periods=1)
    return np.column_stack((q / 2, hist.median() / 2, hist.max() / 2, hist.min() / 2, raw, fast,
                            slow, fast - initial, variation, v, x, valid, np.sqrt(age), age))


def from_file(path):
    frame = pd.read_csv(path, usecols=COLUMNS)[COLUMNS].to_numpy()
    rows = np.flatnonzero(np.isfinite(frame).all(axis=1))
    return frame[rows], rows
