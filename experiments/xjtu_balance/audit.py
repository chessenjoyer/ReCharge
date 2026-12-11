"""Independently replay charge integrals from MAT files and audit causality."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat

from experiments.xjtu_balance.experiment import OUT
from experiments.xjtu_balance.kernel import history
from experiments.xjtu_balance.observer import observer
from experiments.xjtu_balance.signals import SIGNATURE, design, from_file, measured, paired_rows
from experiments.xjtu_pooled.protocol import Protocol


def integrate(record):
    """Sum current over elapsed intervals in the first charging stage."""
    i = np.asarray(record["current_A"]).ravel()
    t = np.asarray(record["relative_time_min"]).ravel()
    v = np.asarray(record["voltage_V"]).ravel()
    invalid = ~(np.isfinite(i) & np.isfinite(t) & np.isfinite(v))
    active = np.flatnonzero((abs(i) > .04) | invalid)
    if not len(active):
        return np.nan
    a = active[0]
    stops = np.flatnonzero((np.diff(t[a:]) < 0) | invalid[a+1:] | (i[a+1:] < -.04))
    if invalid[a] or i[a] < 0 or not len(stops):
        return np.nan
    end = a + stops[0] + 1
    current = i[a:end-1]
    return np.dot(np.maximum(0, current) * (current > .04), np.diff(t[a:end])) / 60.


def audit(archive, path, cache):
    name = path.stem
    x, rows = from_file(path)
    meta = json.loads((cache / (name + ".json")).read_bytes())
    if archive.getinfo(meta["member"]).CRC != meta["crc32"]:
        raise ValueError("Unexpected archive member")
    full, q, valid = measured(cache, name, x)
    with archive.open(meta["member"]) as f:
        cells = loadmat(f, variable_names=["data"], simplify_cells=True)["data"]
    keys = pd.read_csv(cache / (name + ".csv.gz"), usecols=SIGNATURE)[SIGNATURE].to_numpy()
    ids = list(paired_rows(x, keys))
    integral = np.array([integrate(cells[i]) for i in ids])
    np.testing.assert_allclose(q[valid], integral[valid], rtol=0, atol=1e-10)
    if not np.all(np.diff(ids) > 0):
        raise ValueError("Charge reused")
    inputs = x, rows, full, q, valid
    features = design(*inputs)
    tests = [1, 2, 8, 9, 31, 32, len(q) // 2, len(q)]
    for fn in (observer, history):
        all_rows = fn(features)
        for size in tests:
            prefix = design(*(a[:size] for a in inputs))
            np.testing.assert_allclose(fn(prefix), all_rows[:size], rtol=0, atol=1e-10)
    return dict(cell=name, rows=len(x), integrals=int(valid.sum()), fallback=int((~valid).sum()),
                max_charge_diff_Ah=np.abs(q[valid]-integral[valid]).max(), prefix_checks=2*len(tests))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()
    protocol = Protocol(args.artifacts)
    records = []
    with ZipFile(args.archive) as source:
        for files in protocol.heldout.values():
            for path in files:
                records.append(audit(source, path, args.cache))
                print(records[-1], flush=True)
    pd.DataFrame(records).to_csv(OUT / "audit.csv", index=False)
