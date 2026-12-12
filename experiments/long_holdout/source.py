"""Download and index the eight raw UMD CALCE CX2 archives."""

import argparse
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import re
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
PLAN = json.loads((ROOT / "protocol.json").read_bytes())
FOLDS = {cell: n for cells in PLAN["rates"].values() for n, cell in enumerate(cells[:3])}
TEST = [cells[-1] for cells in PLAN["rates"].values()]
CELLS = [*FOLDS, *TEST]


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_excel(raw):
    from python_calamine import CalamineWorkbook

    fields = {"Date_Time": "stamp", "Step_Time(s)": "t", "Cycle_Index": "cycle",
              "Step_Index": "step", "Current(A)": "i", "Voltage(V)": "v"}
    with CalamineWorkbook.from_filelike(io.BytesIO(raw)) as book:
        for name in book.sheet_names:
            if name.startswith("Channel"):
                rows = book.get_sheet_by_name(name).to_python()
                if len(rows) < 2:
                    continue
                x = pd.DataFrame(rows[1:], columns=rows[0])[list(fields)].rename(columns=fields)
                x["stamp"] = pd.to_datetime(x.stamp)
                yield x


def read_text(raw, name):
    """The text logger records minutes, milliamps and millivolts."""
    fields = {"Time": "minute", "mA": "i", "mV": "v", "Pgm step": "step"}
    x = pd.read_csv(io.BytesIO(raw), sep="\t", usecols=list(fields)).rename(columns=fields)
    x[["i", "v"]] /= 1000.
    m, d, y = re.search(r"CX2_\d+_(\d+)_(\d+)b?_(\d+)", name, re.I).groups()
    x["stamp"] = datetime(2000 + int(y), int(m), int(d))
    x["cycle"] = (x.step.eq(1) & x.step.shift().ne(1)).cumsum()
    x["t"] = (x.minute - x.minute.groupby(x.step.ne(x.step.shift()).cumsum()).transform("first")) * 60
    x["step"] = x.step.map({1: 2, 2: 7, 0: 8})
    x["txt"] = 1.
    return x.drop(columns="minute")


def build_cache(archive, cache):
    sessions = []
    seen = set()
    with ZipFile(archive) as source:
        for name in sorted(source.namelist()):
            if name.endswith(".txt"):
                blocks = [read_text(source.read(name), name)]
            elif name.endswith(".xlsx"):
                blocks = read_excel(source.read(name))
            else:
                continue
            for block in blocks:
                if block.empty or block.isna().any().any():
                    raise ValueError(f"Missing telemetry in {name}")
                stamp = block.pop("stamp")
                # Deduplicate copies by sensor trace; do not use labels for matching.
                signature = hashlib.sha256(block.to_numpy(dtype="<f8").tobytes()).digest()
                if signature not in seen:
                    sessions.append((stamp.iloc[0], stamp.iloc[-1], name, block))
                    seen.add(signature)
    sessions.sort(key=lambda t: (t[0], t[2]))
    blocks = []
    for j, (first, last, name, x) in enumerate(sessions):
        if j and sessions[j-1][1] > first:
            raise ValueError(f"Overlapping source files {name} and {sessions[j-1][2]}")
        if "txt" not in x:
            x = x.assign(txt=0.)
        blocks.append(x.assign(session=j))
    frame = pd.concat(blocks, ignore_index=True)
    np.savez(cache, **{c: frame[c].to_numpy(dtype=float) for c in frame})
    print(cache.stem, len(sessions), "sessions", len(frame), "rows",
          frame.step.value_counts().to_dict(), flush=True)


def prepare(data, cells):
    data.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "sources.json"
    manifest = json.loads(manifest_path.read_bytes()) if manifest_path.exists() else {}
    for cell in cells:
        archive = data / f"{cell}.zip"
        if not archive.exists():
            with urlopen(PLAN["source"] + archive.name, timeout=120) as r:
                body = r.read()
            if manifest and hashlib.sha256(body).hexdigest() != manifest[cell]:
                raise ValueError("Unexpected archive hash")
            archive.write_bytes(body)
        if manifest and digest(archive) != manifest[cell]:
            raise ValueError(f"Source changed for {cell}")
        build_cache(archive, data / f"{cell}.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cells", nargs="+", choices=CELLS, default=CELLS)
    args = parser.parse_args()
    prepare(args.data, args.cells)
