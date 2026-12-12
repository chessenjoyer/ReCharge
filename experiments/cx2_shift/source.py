"""Read the CX2 temperature and 3C series, retaining only electrical logs."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from experiments.long_holdout.source import digest, read_excel, read_text

ROOT = Path(__file__).parent
PLAN = json.loads((ROOT / "protocol.json").read_bytes())
TEST = list(PLAN["test"])


def prepare(data, cell):
    path = data / f"{cell}.zip"
    expected = json.loads((ROOT / "sources.json").read_bytes())[cell]
    if not path.exists():
        with urlopen(PLAN["source"] + path.name, timeout=180) as handle:
            payload = handle.read()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"{cell}: unexpected download")
        path.write_bytes(payload)
    if digest(path) != expected:
        raise ValueError("Source archive changed")
    blocks, seen = [], set()
    with ZipFile(path) as source:
        for name in sorted(source.namelist()):
            if cell == "CX2_4" and name.endswith(".txt") and "/source data/" in name:
                parts = [read_text(source.read(name), name)]
            elif cell == "CX2_8" and name.endswith(".xlsx"):
                parts = read_excel(source.read(name))
            else:
                continue
            for block in parts:
                if block.isna().any().any():
                    raise ValueError(f"Missing telemetry in {name}")
                stamp = block.pop("stamp")
                fingerprint = hashlib.sha256(block.to_numpy(dtype="<f8").tobytes()).digest()
                if fingerprint not in seen:
                    seen.add(fingerprint)
                    blocks.append((stamp.iloc[0], stamp.iloc[-1], name, block))
    blocks.sort(key=lambda t: (t[0], -len(t[3]), t[2]))
    frames = []
    previous = None
    for start, end, name, block in blocks:
        if previous is not None and previous[1] > start:
            if previous[0] == start and previous[3].iloc[:len(block)].equals(block):
                print("Duplicate export prefix", name, len(block), flush=True)
                continue
            raise ValueError(f"Overlapping files: {name} and {previous[2]}")
        frames.append(block.assign(session=len(frames)))
        previous = start, end, name, block
    frame = pd.concat(frames, ignore_index=True)
    np.savez(data / f"{cell}.npz", **{c: frame[c].to_numpy(dtype=float) for c in frame})
    print(cell, len(frames), len(frame), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--cells", nargs="+", choices=TEST, default=TEST)
    args = cli.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    for name in args.cells:
        prepare(args.data, name)
