"""Read the pinned 1 Hz NCM-18650 release without exposing discharge records at prediction."""

import hashlib
import json
from pathlib import Path
import re
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
import pandas as pd

from soh.online.charge import measurements
from soh.online.features import charge_history

ROOT = Path(__file__).parent
VERSION = "ddc3085eeb3fff91d985910b9d3aa5fd48389a5c"
SOURCES = json.loads((ROOT / "sources.json").read_bytes())
NOMINAL_AH = 1.25
CYCLES = range(1, 11)
KEY = ["cell", "cycle"]


def download(folder):
    for rel, expected in SOURCES.items():
        path = folder / Path(rel).name
        if not path.is_file():
            url = f"https://raw.githubusercontent.com/BatteryPHM-ZJU/SOH-estimation/{VERSION}/{quote(rel)}"
            with urlopen(url, timeout=60) as source:
                data = source.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"{rel}: source mismatch")
            path.write_bytes(data)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{path}: existing file differs from source")


def read_cell(folder, cell):
    path = folder / f"{cell}_first_10_cycle.json"
    data = path.read_bytes()
    expected = next(value for key, value in SOURCES.items() if Path(key).name == path.name)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{cell}: source mismatch")
    return data.decode("utf-8-sig")


def charge_signals(text):
    """Only decode each charge JSON object. No dependence on cumulative Ah fields."""
    decoder = json.JSONDecoder()
    result = []
    for m in re.finditer(r'"Charge_(\d+)"\s*:\s*', text):
        cycle = int(m.group(1))
        obj, _ = decoder.raw_decode(text, m.end())
        if cycle != len(result) + 1 or obj["Cycle_ID"] != cycle:
            raise ValueError("Nonconsecutive charge IDs")
        record = obj["Record_Info"]
        i, v, t = [np.asarray(record[k], float) for k in ("Current_A", "Voltage_V", "Temp_C")]
        if not np.isfinite(np.stack([i, v, t])).all() or i.min() < 0:
            raise ValueError(f"Bad charging signal in cycle {cycle}")
        row = measurements(dict(relative_time_min=np.arange(len(i))/60, current_A=i,
                                voltage_V=v, temperature_C=t))
        for name in ("q", "above3.8", "above4.1", "above4.19"):
            row[name] *= 2.0 / NOMINAL_AH  # XJTU reader expresses these four in units of 2 Ah.
        result.append(dict(available=1., **row))
    if len(result) != len(CYCLES):
        raise ValueError("Charge count differs from the release")
    return pd.DataFrame(result)


def features(folder, names):
    blocks = []
    for cell in names:
        raw = charge_signals(read_cell(folder, cell))
        x = charge_history(raw)
        for k in CYCLES:
            np.testing.assert_allclose(x.iloc[:k], charge_history(raw.iloc[:k]), rtol=0, atol=1e-12)
        x.index = pd.MultiIndex.from_product([[cell], CYCLES], names=KEY)
        blocks.append(x)
    return pd.concat(blocks, verify_integrity=True)


def labels(folder, names):
    """Read the discharge immediately following each recorded charge, without thresholding Q."""
    pairs = []
    for cell in names:
        records = json.loads(read_cell(folder, cell))
        keys = list(records)
        for cycle in CYCLES:
            pos = keys.index(f"Charge_{cycle:03}") + 1
            if pos == len(keys):
                continue  # no later operation recorded
            if keys[pos] != f"Discharge_{cycle:03}":
                raise ValueError(f"Unpaired operation {keys[pos]} in {cell}")
            q = records[keys[pos]]["Summary_Info"]["Q_Ah"]
            pairs.append((cell, cycle, q/NOMINAL_AH))
    return pd.DataFrame(pairs, columns=KEY + ["target"]).set_index(KEY, verify_integrity=True).target
