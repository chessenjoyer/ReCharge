"""Verify the exceptionally long training discharge against the original instrument counter."""
import argparse
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .source import PLAN


def duplicates(data):
    cols = ["q", "seconds", "initial_I", "initial_V", "average_V", "v2", "v10",
            "v60", "v180", "v600", "above4.19"]
    frame = pd.concat([pd.read_csv(data / f"{part}.csv.gz", usecols=["cell", *cols],
                                   float_precision="round_trip").assign(role=part)
                       for part in ("dev", "test")], ignore_index=True)
    if frame.groupby(cols).cell.nunique().max() > 1:
        raise ValueError("An identical charge signature occurs on two different cells")
    frame["repeats"] = frame.duplicated(cols)
    return frame.groupby(["role", "cell"]).repeats.agg(["size", "sum"]).reset_index()


def counter_check(archive):
    name = "CX2_16/CX2_16_10_4_11.xlsx"
    with ZipFile(archive) as source:
        cycle = pd.read_excel(io.BytesIO(source.read(name)), sheet_name=1, engine="calamine")
    block = cycle.loc[(cycle.Cycle_Index == 43) & (cycle.Step_Index == 7)]
    time = block["Step_Time(s)"].to_numpy()
    current = block["Current(A)"].to_numpy()
    counter = block["Discharge_Capacity(Ah)"].to_numpy()
    area = -np.dot(np.diff(time, prepend=0.), current)/3600.
    return pd.DataFrame([dict(file=name, cycle=43, step=7, samples=len(block),
                              duration_s=time[-1], max_gap_s=np.diff(time).max(),
                              integral_ah=area, counter_delta_ah=counter[-1]-counter[0],
                              nominal_ah=PLAN["nominal_ah"])])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=Path("runs/cx2"))
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    check = counter_check(args.data / "CX2_16.zip")
    check.to_csv(args.out / "counter.csv", index=False)
    duplicates(args.data).to_csv(args.out / "repeats.csv", index=False)
    print(check.to_string(index=False))
