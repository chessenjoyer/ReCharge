"""Extract only charge-side signals. Keep missing discharge labels separate from the history."""
import argparse
import hashlib
import io
import mmap
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat

from soh.online.features import SIGNALS

KEY = ["cell", "row"]
THERMAL = [k for k in SIGNALS if k.startswith(("temp", "heating", "cooling"))]


def trace(t, i, v, q, temp=None):
    """Time in seconds, current in A, accumulated charge as a fraction of nameplate Ah."""
    if (np.diff(t) < 0).any() or (np.diff(q) < 0).any() or not np.isfinite([t, i, v, q]).all():
        raise ValueError("Invalid trace")
    dq = np.diff(q)
    avg = np.average((v[:-1] + v[1:]) / 2, weights=dq) if dq.sum() else v.mean()
    s = dict(q=q[-1], initial_I=i[0], initial_V=v[0], average_V=avg, seconds=t[-1], available=1.)
    for seconds in (2, 10, 60, 180, 600):
        s[f"v{seconds}"] = np.interp(seconds, t, v)
    for voltage in (3.8, 4.1, 4.19):
        s[f"above{voltage}"] = q[-1] - np.interp(voltage, np.maximum.accumulate(v), q)
    for current in (.2, .5):
        s[f"tail{current}"] = t[-1] - np.interp(-current, -np.minimum.accumulate(i), t)
    if temp is not None:
        s.update(temperature_start=temp[0], temperature_peak=temp.max(), temperature_end=temp[-1],
                 temperature_mean=temp.mean(), heating=temp[-1] - temp[0], cooling=temp.max() - temp[-1],
                 temp_early=temp[min(20, len(temp) - 1)] - temp[0])
    return s


def nasa(root):
    signals, labels = [], []
    for cell in ("B0005", "B0006", "B0007", "B0018"):
        cycles = loadmat(root / f"{cell}.mat", simplify_cells=True)[cell]["cycle"]
        pending = None
        for row, cycle in enumerate(cycles):
            data = cycle["data"]
            if cycle["type"] == "charge":
                t = data["Time"]
                i, v, temp = (pd.Series(data[k + "_measured"]).ffill().to_numpy()
                              for k in ("Current", "Voltage", "Temperature"))
                q = np.r_[0., np.cumsum(np.where(i[:-1] > .04, i[:-1], 0) * np.diff(t) / 7200.)]
                signals.append(dict(cell=cell, row=row, **trace(t - t[0], i, v, q, temp)))
                pending = row
            elif cycle["type"] == "discharge" and pending is not None:
                labels.append((cell, pending, data["Capacity"] / 2.))
                pending = None
    return signals, labels


def calce(root):
    signals, labels = [], []
    for cell in ("CS2_35", "CS2_36", "CS2_37", "CS2_38"):
        with np.load(root / f"{cell}.npz") as f:
            data = pd.DataFrame({k: f[k] for k in ["t", "i", "v", "step", "stamp", "session", "cycle"]})
        if not data.stamp.is_monotonic_increasing:
            raise ValueError("Unsorted CS2 sessions")
        data["row"] = data.groupby(["session", "cycle"], sort=False).ngroup()
        charging = data[data.step.isin([2, 4])]
        for row, part in charging.groupby("row"):
            t, i, v, step = part[["t", "i", "v", "step"]].to_numpy().T
            dt = np.diff(t, prepend=0.)
            dt[step == 4] = np.diff(t[step == 4], prepend=0.)
            q = np.cumsum(np.maximum(i, 0) * dt / (3600 * 1.1))
            signals.append(dict(cell=cell, row=row, **trace(np.cumsum(dt), i, v, q)))
        discharge = data[data.step == 7]
        complete = set(data.loc[data.step == 8, "row"])
        dt = discharge.groupby("row").t.diff().fillna(discharge.t)
        amounts = (-discharge.i * dt / (3600 * 1.1)).groupby(discharge.row).sum()
        if not (charging.groupby("row").stamp.max().loc[amounts.index] <
                discharge.groupby("row").stamp.min()).all():
            raise ValueError("Overlapping charge/discharge")
        labels.extend((cell, row, y) for row, y in amounts.items() if row in complete)
    return signals, labels


def oxford(root):
    data = loadmat(root / "Oxford_Battery_Degradation_Dataset_1.mat", simplify_cells=True)
    signals, now, later = [], [], []
    for cell in [f"Cell{k}" for k in range(1, 9)]:
        records = {int(k[3:]): v for k, v in data[cell].items()}
        starts = pd.Series({k: r["C1ch"]["t"][0] for k, r in records.items()})
        ambiguous = set(starts[starts.duplicated(keep=False)].index)
        seen = set()
        for row, cycle in sorted(records.items()):
            ch = cycle["C1ch"]
            if ch["t"][0] in seen:
                continue
            seen.add(ch["t"][0])
            t = (ch["t"] - ch["t"][0]) * 86400.
            q = (ch["q"] - ch["q"][0]) / 740.
            current = np.diff(q) * 3600. * .74 / np.diff(t)
            signals.append(dict(cell=cell, row=row, **trace(t, np.r_[current[0], current], ch["v"], q, ch["T"])))
            slow = cycle["OCVdc"]
            values = slow["q"][slow["t"] < cycle["OCVch"]["t"][0]]
            if slow["t"][0] <= ch["t"][-1]:
                raise ValueError("Overlapping control tests")
            now.append((cell, row, (values[0] - values[-1]) / 740.))
            if row + 100 in records and not ({row, row + 100} & ambiguous):
                fast = records[row + 100]["C1dc"]
                if fast["t"][0] <= ch["t"][-1]:
                    raise ValueError("Invalid forecast order")
                later.append((cell, row, (fast["q"][0] - fast["q"][-1]) / 740.))
    return signals, now, later


def patrizi(root):
    signals, labels = [], []
    with ZipFile(root / "EIS_aging_dataset_CSV.zip") as source:
        for cell in (f"B{k}" for k in range(1, 7)):
            with source.open(f"EIS_aging_dataset_CSV/summary/{cell}_summary.csv") as handle:
                y = pd.read_csv(handle, usecols=["Cycle", "Cap_dis"])
            labels.extend((cell, k - 1, val / 2.5) for k, val in zip(y.Cycle, y.Cap_dis))
            parts = []
            for name in sorted(p for p in source.namelist() if f"/complete/{cell}_complete_part" in p):
                with source.open(name) as handle:
                    group = pd.read_csv(handle, usecols=["Cycle", "StepIndex", "Time", "Current", "Voltage", "Temp"])
                parts.append(group[group.StepIndex.isin([3, 4, 7])])
            data = pd.concat(parts, ignore_index=True)
            data["Time"] = pd.to_datetime(data.Time, format="%Y-%m-%dT%H:%M:%S.%f")
            for k, part in data.groupby("Cycle"):
                charge = part[part.StepIndex.isin([3, 4])]
                if charge.Time.iloc[-1] >= part.loc[part.StepIndex == 7, "Time"].iloc[0]:
                    raise ValueError("Discharge before charge end")
                t = (charge.Time - charge.Time.iloc[0]).dt.total_seconds().to_numpy()
                i, v, temp = charge[["Current", "Voltage", "Temp"]].to_numpy().T
                q = np.r_[0., np.cumsum((i[:-1] + i[1:]) * np.diff(t) / (7200. * 2.5))]
                signals.append(dict(cell=cell, row=k - 1, **trace(t, i, v, q, temp)))
    return signals, labels


def read_window(stream, start, end):
    lo, hi = stream.find(b"\n") + 1, len(stream)
    while hi - lo > 4096:
        mid = stream.find(b"\n", (lo + hi) // 2) + 1
        if int(stream[mid:stream.find(b";", mid)]) < start:
            lo = mid
        else:
            hi = mid
    stream.seek(lo)
    lines = []
    for line in iter(stream.readline, b""):
        t = int(line.partition(b";")[0])
        if t >= end:
            break
        if t >= start:
            lines.append(line)
    return np.loadtxt(io.BytesIO(b"".join(lines)), delimiter=";", usecols=(0, 1, 3, 4), ndmin=2)


def kit(root, logs):
    signals = []
    index = pd.read_csv(root / "features.csv", usecols=KEY + ["duration", "integral"])
    windows = pd.read_csv(root / "pairing.csv", usecols=KEY + ["last_input_end_unix", "trace_sha256"])
    index = index.merge(windows, on=KEY, how="left", validate="one_to_one")
    if len(index) != 3993 or not index.trace_sha256.is_unique:
        raise ValueError("Unexpected KIT charge index")
    for cell, block in index.groupby("cell"):
        path, = logs.glob(f"cell_log_age_30s_{cell.replace('-', '_')}_*.csv")
        with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as stream:
            for r in block.itertuples():
                end = int(r.last_input_end_unix) - 1665593100
                z = read_window(stream, end - r.duration, end)
                if hashlib.sha256(z[:, 1:].tobytes()).hexdigest() != r.trace_sha256:
                    raise ValueError(f"Trace mismatch {cell} {r.row}")
                ts, v, i, temp = z.T
                q = np.cumsum(i * 30 / (3600 * 3.))
                np.testing.assert_allclose(q[-1], r.integral / 100, rtol=0, atol=1e-12)
                signals.append(dict(cell=cell, row=r.row, **trace(ts - ts[0] + 30, i, v, q, temp)))
    y = pd.read_csv(root / "labels.csv")
    return signals, list(zip(y.cell, y.row, y.target / 100))


def save(out, task, signals, labels):
    frame = pd.DataFrame(signals).sort_values(KEY)
    y = pd.DataFrame(labels, columns=KEY + ["target"]).sort_values(KEY)
    if frame.duplicated(KEY).any() or y.duplicated(KEY).any():
        raise ValueError("Duplicate observation")
    target = frame.merge(y, on=KEY, how="inner", validate="one_to_one")
    if len(target) != len(y) or not np.isfinite(frame.drop(columns=KEY)).all().all():
        raise ValueError("Unpaired labels or invalid charge inputs")
    frame.to_csv(out / f"{task}_x.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    y.to_csv(out / f"{task}_y.csv", index=False)
    print(task, frame.cell.nunique(), len(frame), len(y), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--logs", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--tasks", nargs="*", default=["nasa", "calce", "oxford", "kit", "patrizi"])
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for task in args.tasks:
        if task == "oxford":
            x, now, later = oxford(args.source / task)
            save(args.out, "OCVdc_now", x, now)
            save(args.out, "C1dc_100", x, later)
        elif task == "kit":
            save(args.out, task, *kit(args.source / "external", args.logs))
        else:
            load = {"nasa": nasa, "calce": calce, "patrizi": patrizi}[task]
            save(args.out, task, *load(args.source / task))
