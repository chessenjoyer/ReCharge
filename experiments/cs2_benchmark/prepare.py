"""Download the four CALCE CS2 archives and rebuild the benchmark inputs."""
import argparse
import gzip
import hashlib
import io
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

from experiments.charge_transfer.extract import calce, save
from experiments.charge_transfer.prepare import cs2

SOURCE = "https://web.calce.umd.edu/batteries/data/"
ARCHIVES = {
    "CS2_35": "84d88cb98a43c02049f16c78806a78ec19084776ea5df8a4b7c2f8f7ba4589e5",
    "CS2_36": "2e674f58bb6dc005c73bef10e87edbbd97afd041dde77a1d461a3c4ecac1b027",
    "CS2_37": "8ed8aecbcbea2bcb17f455923a974be01ea21d7389210e1912d177de5b6af4a5",
    "CS2_38": "98787427c10478425efd4f54d823805724daff1d2fcbd822b3a2d7006a1051d8",
}
# Compare CSV content, independent of gzip headers and platform line endings.
TABLES = {
    "calce_x.csv.gz": "42ec1b17a3df11a5db2dd58a6cd4f2dcbcc98acd343d98f7b88901ac9b7e9740",
    "calce_y.csv": "2905487fe8e2816e51d7d0acee41537d8ea8c20d1ac91c25b47e8f234c35b498",
}


def verify_archive(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {path}. Check the CALCE release.")


def archive(root, cell):
    path = root / f"{cell}.zip"
    if path.exists():
        verify_archive(path, ARCHIVES[cell])
        return path
    url = SOURCE + path.name
    print(f"Downloading {url}", flush=True)
    with tempfile.TemporaryDirectory(dir=root) as work:
        tmp = Path(work) / path.name
        with urlopen(url, timeout=120) as response, tmp.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        verify_archive(tmp, ARCHIVES[cell])
        tmp.replace(path)
    return path


def verify_tables(root):
    for name, expected in TABLES.items():
        path = root / name
        data = path.read_bytes()
        if path.suffix == ".gz":
            data = gzip.decompress(data)
        actual = hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()
        if actual != expected:
            raise ValueError(f"Unexpected CSV content in {path}: {actual}")


def counter_readings(path):
    """Cross-check against meter increments. These counters never enter the model."""
    from python_calamine import CalamineWorkbook

    start_times = {}
    with ZipFile(path) as source:
        for name in sorted(p for p in source.namelist() if p.endswith(".xlsx")):
            book = CalamineWorkbook.from_filelike(io.BytesIO(source.read(name)))
            for sheet in book.sheet_names:
                if not sheet.startswith("Channel"):
                    continue
                rows = book.get_sheet_by_name(sheet).to_python()
                frame = pd.DataFrame(rows[1:], columns=rows[0])
                last = frame.groupby(["Cycle_Index", "Step_Index"], sort=False).last()
                charge = last["Charge_Capacity(Ah)"].unstack()
                discharge = last["Discharge_Capacity(Ah)"].unstack()
                q = charge.get(4, charge[2]).fillna(charge[2]) - charge[1]
                y = discharge.reindex(columns=[7])[7] - discharge.reindex(columns=[6])[6]
                values = pd.DataFrame({"q": q, "target": y}) / 1.1
                stamp = pd.Timestamp(frame["Date_Time"].iloc[0])
                if stamp in start_times:
                    pd.testing.assert_frame_equal(start_times[stamp], values, check_exact=True)
                start_times[stamp] = values
    print(f"{path.stem}: {len(start_times)} sessions")
    return pd.concat([start_times[t] for t in sorted(start_times)], ignore_index=True)


def check_meters(raw, out):
    meter = pd.concat({cell: counter_readings(raw / f"{cell}.zip") for cell in ARCHIVES},
                      names=["cell", "row"])
    for field, name in (("q", "calce_x.csv.gz"), ("target", "calce_y.csv")):
        observed = pd.read_csv(out / name, index_col=["cell", "row"])[field]
        delta = (meter.loc[observed.index, field] - observed).abs() * 100
        if delta.isna().any():
            raise ValueError(f"Missing counter readings for {field}")
        print(f"{field}: n={len(delta)} mean={delta.mean():.6f} max={delta.max():.6f} pp")


def prepare(raw, out, reference=None):
    if reference is not None:
        if reference.resolve() == out.resolve():
            raise ValueError("Reference and output must be separate directories")
        verify_tables(reference)
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as folder:
        work = Path(folder)
        for cell in ARCHIVES:
            cs2(archive(raw, cell), work)
            print(f"{cell} converted", flush=True)
        save(work, "calce", *calce(work))
        verify_tables(work)
        for name in TABLES:
            (work / name).replace(out / name)
    print(f"Verified both CS2 tables in {out}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=Path("runs/cs2_raw"))
    cli.add_argument("--out", type=Path, default=Path("runs/cs2_data"))
    cli.add_argument("--reference", type=Path, help="Also verify a pre-existing pair of tables.")
    cli.add_argument("--check-meters", action="store_true", help="Audit charge/discharge counters.")
    args = cli.parse_args()
    prepare(args.raw, args.out, args.reference)
    if args.check_meters:
        check_meters(args.raw, args.out)
