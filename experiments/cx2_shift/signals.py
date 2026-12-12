"""Recognize repeated charge/discharge programs without consulting their capacities."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.long_holdout.signals import feature_rows, history, labels, KEY
from .source import TEST


def phases(frame):
    # This cycler logs several complete 3C events under the very same Cycle_Index.
    step = frame.step
    charged = step.isin([1, 2, 7, 8])
    reset = step.eq(step.shift()) & frame.t.diff().lt(0)
    starts = charged & (~charged.shift(fill_value=False) | frame.session.ne(frame.session.shift()) | reset)
    rows = frame.assign(row=starts.cumsum(), txt=0.)
    rows["phase"] = np.where(step <= 5, "reference", "load")
    rows["step"] = step.map({1:2, 2:4, 4:7, 5:8, 7:2, 8:4, 11:7, 12:8}).fillna(0.)
    return rows


def raw_table(data, cell):
    with np.load(data / f"{cell}.npz") as source:
        frame = pd.DataFrame(dict(source))
    if cell == "CX2_4":
        return frame.assign(row=frame.groupby(["session", "cycle"], sort=False).ngroup(),
                            phase="chamber")
    return phases(frame)


def inputs(data):
    frames = []
    for cell in TEST:
        raw = raw_table(data, cell)
        values = feature_rows(raw)
        x = history(values)
        for k in (3, 60, len(x)//2, len(x)-1):
            pd.testing.assert_frame_equal(history(values.iloc[:k]), x.iloc[:k], check_exact=True)
        frames.append(x.assign(cell=cell, row=values.row.to_numpy(), order=np.arange(1, len(x)+1)))
        print(cell, x.shape, flush=True)
    return pd.concat(frames, ignore_index=True).set_index(KEY, verify_integrity=True)


def references(data):
    frames = []
    for cell in TEST:
        raw = raw_table(data, cell)
        y = labels(raw)
        phase = raw.loc[raw.step == 7].groupby("row").phase.first()
        frames.append(y.to_frame().join(phase).reset_index().assign(cell=cell))
    return pd.concat(frames, ignore_index=True).set_index(KEY, verify_integrity=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    path = cli.parse_args().data
    inputs(path).to_csv(path / "test.csv.gz")
