"""Extract only the first charging stage of each XJTU record."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat


def measurements(record):
    t = np.atleast_1d(record["relative_time_min"]) * 60.
    i = np.atleast_1d(record["current_A"])
    active = np.flatnonzero(abs(i) > .04)
    if not len(active) or i[active[0]] <= 0:
        return {}
    a = active[0]
    end = np.flatnonzero((np.diff(t[a:]) < 0) | (i[a+1:] < -.04))
    b = a + 1 + end[0] if len(end) else len(i)
    if b - a < 3:
        return {}
    t = t[a:b] - t[a]
    i = np.maximum(0., i[a:b])
    v = np.atleast_1d(record["voltage_V"])[a:b]
    temp = np.atleast_1d(record["temperature_C"])[a:b]
    dq = (i[1:] + i[:-1]) * np.diff(t) / 7200.
    q = np.r_[0., dq.cumsum()]
    if not np.isfinite(q[-1]) or q[-1] <= 0:
        return {}
    row = dict(q=q[-1]/2., seconds=t[-1], initial_V=v[0], initial_I=i[0],
               average_V=np.average((v[:-1] + v[1:])/2, weights=dq),
               temperature_start=temp[0], temperature_end=temp[-1],
               temperature_mean=temp.mean(), temperature_peak=temp.max(),
               heating=temp[-1] - temp[0], cooling=temp.max() - temp[-1],
               temp_early=temp[min(20, len(temp)-1)] - temp[0])
    for seconds in (2, 10, 60, 180, 600):
        row[f"v{seconds}"] = np.interp(seconds, t, v)
    for voltage in (3.8, 4.1, 4.19):
        at_voltage = np.interp(voltage, np.maximum.accumulate(v), q)
        row[f"above{voltage}"] = (q[-1] - at_voltage)/2.
    for current in (.2, .5):
        row[f"tail{current}"] = t[-1] - np.interp(-current, -np.minimum.accumulate(i), t)
    return row


def extract_archive(archive, cells, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source:
        for cell in cells:
            names = [name for name in source.namelist() if Path(name).name == cell + ".mat"]
            if len(names) != 1:
                raise ValueError(f"Expected one MAT file for {cell}")
            data = loadmat(BytesIO(source.read(names[0])), simplify_cells=True,
                           variable_names=["data"])["data"]
            pd.DataFrame(map(measurements, data)).to_csv(destination / (cell + ".csv.gz"), index=False)
