"""Only charge-side columns enter the estimator. Test labels are built after prediction."""
import numpy as np
import pandas as pd

from experiments.charge_transfer.extract import THERMAL, trace
from soh.online.features import charge_history
from .source import PLAN

KEY = ["cell", "row"]
NOMINAL = PLAN["nominal_ah"]


def load(path):
    with np.load(path) as raw:
        frame = pd.DataFrame(dict(raw))
    frame["row"] = frame.groupby(["session", "cycle"], sort=False).ngroup()
    if not frame.row.is_monotonic_increasing:
        raise ValueError(f"Duplicated cycle in {path}")
    if "txt" not in frame:
        frame["txt"] = 0.
    return frame


def feature_rows(raw):
    charges = raw.loc[raw.step.isin([2, 4]), ["row", "step", "t", "i", "v"]]
    result = []
    for row, phase in charges.groupby("row"):
        t, i, v, step = phase[["t", "i", "v", "step"]].to_numpy().T
        dt = np.diff(t, prepend=0.)
        dt[step == 4] = np.diff(t[step == 4], prepend=0.)
        if np.any(dt < 0):
            raise ValueError("Non-monotone charge timestamps")
        q = np.cumsum(np.maximum(i, 0.) * dt / (3600 * NOMINAL))
        result.append(dict(row=row, **trace(np.cumsum(dt), i, v, q)))
    return pd.DataFrame(result)


def history(block):
    x = charge_history(block.assign(**dict.fromkeys(THERMAL, 0.)))
    return x.drop(columns=[c for c in x if any(k in c for k in ("temp", "heating", "cooling"))])


def labels(raw):
    last_charge = raw.index.to_series().where(raw.step.isin([2, 4])).groupby(raw.row).max()
    first_discharge = raw.index.to_series().where(raw.step == 7).groupby(raw.row).min()
    if (last_charge >= first_discharge).any():
        raise ValueError("Overlapping charge/discharge")
    # XLSX step 8 confirms completion. TXT must have a subsequent cycle in the same file.
    end = ((raw.txt == 0) & (raw.step == 8)) | ((raw.txt == 1) & (raw.row != raw.row.shift(-1))
                                                & (raw.session == raw.session.shift(-1)))
    discharge = raw.loc[raw.step == 7]
    duration = discharge.groupby("row").t.diff().fillna(discharge.t)
    if (duration < 0).any():
        raise ValueError("Invalid discharge timestamps")
    enough = discharge.groupby("row").size().ge(2)
    values = (-discharge.i * duration / (3600 * NOMINAL)).groupby(discharge.row).sum()
    keep = values.index.isin(raw.row[end]) & enough & values.index.isin(last_charge.dropna().index)
    y = values.loc[keep].rename("target")
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("Invalid discharge integral. No filtering allowed.")
    return y


def inputs(data, cells):
    frames = []
    for cell in cells:
        raw = load(data / f"{cell}.npz")
        signals = feature_rows(raw)
        x = history(signals)
        for k in (3, 60, len(x)//2, len(x)-1):
            pd.testing.assert_frame_equal(history(signals.iloc[:k]), x.iloc[:k], check_exact=True)
        frames.append(x.assign(cell=cell, row=signals.row.to_numpy(), order=np.arange(1, len(x)+1)))
    x = pd.concat(frames, ignore_index=True).set_index(KEY, verify_integrity=True)
    order = x.pop("order")
    return x, order


def targets(data, cells):
    frames = [labels(load(data / f"{c}.npz")).reset_index().assign(cell=c) for c in cells]
    return pd.concat(frames, ignore_index=True).set_index(KEY, verify_integrity=True).target
