"""Verify input integrity and the time boundary without downloading battery logs."""
import gzip
import hashlib
import io

import numpy as np
import pytest

from experiments.cs2_benchmark import prepare


def test_bad_download_never_becomes_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, "urlopen", lambda *a, **k: io.BytesIO(b"server error"))
    with pytest.raises(ValueError, match="SHA-256"):
        prepare.archive(tmp_path, "CS2_35")
    assert not list(tmp_path.iterdir())


def test_cache_must_match_archive_hash(tmp_path, monkeypatch):
    data = b"fixture"
    monkeypatch.setitem(prepare.ARCHIVES, "CS2_35", hashlib.sha256(data).hexdigest())
    path = tmp_path / "CS2_35.zip"
    path.write_bytes(data)
    assert prepare.archive(tmp_path, "CS2_35") == path
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare.archive(tmp_path, "CS2_35")


def test_csv_check_ignores_only_gzip_metadata_and_line_endings(tmp_path, monkeypatch):
    name = "calce_x.csv.gz"
    monkeypatch.setattr(prepare, "TABLES", {name: hashlib.sha256(b"q\n1\n").hexdigest()})
    path = tmp_path / name
    path.write_bytes(gzip.compress(b"q\r\n1\r\n", mtime=123))
    prepare.verify_tables(tmp_path)
    path.write_bytes(gzip.compress(b"q\n0\n"))
    with pytest.raises(ValueError, match="CSV content"):
        prepare.verify_tables(tmp_path)


def extract_example(root, discharge=-1.1, prefix=12, reverse=False):
    stamp = np.arange(12).astype("datetime64[s]")
    if reverse:
        stamp = stamp[::-1]
    fields = {
        "stamp": stamp, "cycle": np.ones(12), "session": np.repeat([10, 4], 6),
        "step": [2, 2, 4, 4, 7, 8] * 2, "t": [1., 3., 1., 2., 1800., 1.] * 2,
        "i": [.55, .55, .3, .1, discharge, 0.] * 2, "v": [3., 4., 4.2, 4.2, 2.7, 3.] * 2,
    }
    for cell in prepare.ARCHIVES:
        np.savez(root / f"{cell}.npz", **{k: np.asarray(v)[:prefix] for k, v in fields.items()})
    return prepare.calce(root)


@pytest.mark.parametrize("cut", [10, 11])  # Before discharge or before the completion marker
def test_features_survive_unobserved_discharge_and_session_restart(tmp_path, cut):
    x, y = extract_example(tmp_path)
    changed_x, changed_y = extract_example(tmp_path, discharge=-.55)
    prefix_x, prefix_y = extract_example(tmp_path, prefix=cut)
    assert x == changed_x == prefix_x
    assert len(x) == len(y) == 8
    assert y[0][2] == pytest.approx(.5)
    assert changed_y[0][2] == pytest.approx(.25)
    assert prefix_y == y[::2]
    assert [row["row"] for row in x] == [0, 1] * 4
    assert x[0]["q"] == pytest.approx((3 * .55 + .3 + .1) / 3960)
    assert not any("target" in row for row in x)


def test_invalid_dates_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unsorted"):
        extract_example(tmp_path, reverse=True)
