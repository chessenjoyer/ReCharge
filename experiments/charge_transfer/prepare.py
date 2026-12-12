"""Rebuild CALCE telemetry and the KIT charge index if no local preprocessing cache exists."""
import argparse
import hashlib
import io
import mmap
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from experiments.charge_transfer.extract import read_window


def cs2(path, out):
    from python_calamine import CalamineWorkbook

    fields = {"Date_Time": "stamp", "Test_Time(s)": "elapsed", "Step_Time(s)": "t",
              "Step_Index": "step", "Cycle_Index": "cycle", "Current(A)": "i", "Voltage(V)": "v"}
    seen, groups = set(), []
    with ZipFile(path) as source:
        for name in sorted(p for p in source.namelist() if p.endswith(".xlsx")):
            book = CalamineWorkbook.from_filelike(io.BytesIO(source.read(name)))
            for sheet in book.sheet_names:
                if not sheet.startswith("Channel"):
                    continue
                rows = book.get_sheet_by_name(sheet).to_python()
                x = pd.DataFrame(rows[1:], columns=rows[0])[list(fields)].rename(columns=fields)
                x["stamp"] = pd.to_datetime(x.stamp)
                signature = hashlib.sha256(pd.util.hash_pandas_object(x, index=False).values.tobytes()).digest()
                if signature not in seen:
                    groups.append(x.assign(session=Path(name).name))
                    seen.add(signature)
    data = pd.concat(sorted(groups, key=lambda g: g.stamp.iloc[0]), ignore_index=True)
    data["session"] = data.session.astype("category").cat.codes
    if not data.stamp.is_monotonic_increasing or data.isna().any().any():
        raise ValueError(f"Invalid timestamps or missing telemetry in {path.name}")
    np.savez(out / f"{path.stem}.npz", **{k: data[k].to_numpy() for k in data})


def kit_index(logs, archive, out):
    rows, labels = [], []
    with ZipFile(archive) as source:
        for path in sorted(logs.glob("cell_log_age_30s_P*.csv")):
            if "_P000_" in path.name:
                continue
            cell = "-".join(path.stem.removeprefix("cell_log_age_30s_").split("_")[:2])
            with source.open(path.name.replace("cell_log_age_30s", "cell_eocv2")) as file:
                table = pd.read_csv(file, sep=";", usecols=["timestamp_s", "cyc_duration_s", "cyc_condition",
                                                             "cyc_charged", "delta_q_dischg_Ah"])
            active = (table.cyc_condition == 2) & (table.cyc_charged == 1)
            with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as stream:
                for number in table.index[active]:
                    event = table.iloc[number]
                    stop = int(event.timestamp_s) - 1665593100
                    a = read_window(stream, stop - 18000, stop - 60 - 29)
                    edges = np.flatnonzero(np.diff(np.r_[False, a[:, 2] > .02, False])).reshape(-1, 2)
                    runs = [(i, j) for i, j in edges if j - i >= 3]
                    if not runs:
                        continue
                    i, j = runs[-1]
                    trace = a[i:j]
                    if i == 0 or j == len(a) or stop - trace[-1, 0] > 1200 or not np.isfinite(trace).all():
                        continue
                    if not (np.diff(trace[:, 0]) == 30).all() or abs(30 * len(trace) - event.cyc_duration_s) > 90:
                        continue
                    if (trace[:, 1] < 2).any() or (trace[:, 1] > 4.3).any():
                        continue
                    rows.append(dict(cell=cell, row=number, duration=30 * len(trace),
                                     integral=100 * trace[:, 2].sum() * 30 / 3600 / 3.,
                                     last_input_end_unix=int(trace[-1, 0] + 30 + 1665593100),
                                     trace_sha256=hashlib.sha256(trace[:, 1:].tobytes()).hexdigest()))
                    if number + 1 == len(table):
                        continue
                    following = table.iloc[number + 1]
                    if following.cyc_condition == 2 and following.cyc_charged == 0:
                        if following.timestamp_s <= event.timestamp_s:
                            raise ValueError("Non-increasing KIT events")
                        labels.append(dict(cell=cell, row=number, target=-100 * following.delta_q_dischg_Ah / 3.))
    index = pd.DataFrame(rows)
    if len(index) != 3993 or len(labels) != 3987 or not index.trace_sha256.is_unique:
        raise ValueError("Unexpected KIT records")
    index[["cell", "row", "duration", "integral"]].to_csv(out / "features.csv", index=False)
    index[["cell", "row", "last_input_end_unix", "trace_sha256"]].to_csv(out / "pairing.csv", index=False)
    pd.DataFrame(labels).to_csv(out / "labels.csv", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--calce", type=Path, help="Folder containing four CS2 ZIP files")
    cli.add_argument("--logs", type=Path, help="KIT 30-second logs")
    cli.add_argument("--events", type=Path, help="KIT cell_eocv2.zip")
    args = cli.parse_args()
    if args.calce:
        target = args.out / "calce"
        target.mkdir(parents=True, exist_ok=False)
        for k in range(35, 39):
            cs2(args.calce / f"CS2_{k}.zip", target)
    if args.logs and args.events:
        target = args.out / "external"
        target.mkdir(parents=True, exist_ok=False)
        kit_index(args.logs, args.events, target)
