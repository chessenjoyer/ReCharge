"""Additional input-only sensitivity. Primary queries and labels are unchanged."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.charge_transfer.extract import trace
from experiments.long_holdout.fit import read
from experiments.long_holdout.signals import history, KEY
from .signals import raw_table
from .source import PLAN, ROOT

SENSITIVITY = json.loads((ROOT / "sensitivity.json").read_bytes())


def capped(raw):
    result = []
    audit = []
    for row, phase in raw.loc[raw.step == 2].groupby("row"):
        t, i, v = phase[["t", "i", "v"]].to_numpy().T
        dt = np.diff(t, prepend=0.)
        cap = SENSITIVITY["max_seconds"]
        if (dt < 0).any():
            raise ValueError("Nonmonotone charging times")
        q = np.cumsum(np.maximum(i, 0.) * np.minimum(cap, dt) / (3600 * PLAN["nominal_ah"]))
        result.append(dict(row=row, **trace(np.cumsum(dt), i, v, q)))
        if np.any(dt > cap):
            audit.append(dict(row=row, seconds=dt.max(), affected_intervals=int((dt > cap).sum())))
    records = pd.DataFrame(result)
    block = history(records)
    return block.assign(row=records.row.to_numpy()).set_index("row"), pd.DataFrame(audit)


def prepare(data):
    cell = SENSITIVITY["cell"]
    x = read(data / "test.csv.gz")
    replace, events = capped(raw_table(data, cell))
    old = x.loc[cell]
    pd.testing.assert_index_equal(replace.index, old.index)
    mask = ~old.index.isin(events.row)
    np.testing.assert_array_equal(old.q[mask], replace.q[mask])
    np.testing.assert_array_equal(old.seconds, replace.seconds)
    events["q_original"] = old.q.loc[events.row].to_numpy()
    events["q_capped"] = replace.q.loc[events.row].to_numpy()
    x.loc[(cell, slice(None)), list(replace)] = replace.to_numpy()
    x.to_csv(data / "test_capped.csv.gz")
    print(events.to_string(index=False), flush=True)
    return events


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=Path("runs/cx2_shift"))
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    prepare(args.data).to_csv(args.out / "gaps.csv", index=False)
