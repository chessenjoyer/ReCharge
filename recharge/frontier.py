"""Validate the saved XJTU experiment before reproducing its two score tables."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.xjtu_frontier import run_charge as trial
from soh.xjtu.evaluation import paired_changes, regime_scores


def compare_to_chargegate(current, previous):
    """Keep the original cells and all five runs paired for the bootstrap."""
    keys = ["group", "cell", "seed", "n"]

    def scores(frame, name, suffix):
        return frame[keys].assign(model=name, rmse_pp=frame["blend_rmse_pp"+suffix],
                                  mape_pct=frame["blend_mape_pct"+suffix])

    paired = pd.concat([scores(current, "new", ""), scores(previous, "gate", "_gate")])
    summary = regime_scores(paired.rename(columns={"n": "rows"}), include_peng=False)
    intervals = paired_changes(paired, reference="gate", model="new")
    return summary, intervals


def verify_inputs():
    root = trial.RESULTS
    manifest = json.loads((root / "sha256.json").read_bytes())
    for name, digest in manifest.items():
        path = root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Archive checksum mismatch: {name}")
    plan = json.loads((root / "plan.json").read_bytes())
    if trial.fingerprint() != plan["source"]:
        raise ValueError("The published training code differs from the validation plan")
    train, test = set(trial.FOLDS), set(trial.TEST)
    if (len(train), len(test)) != (42, 13) or train & test:
        raise ValueError("Unexpected XJTU split")
    alignment = trial.load_table(root / "alignment.csv.gz")
    if set(alignment.index.get_level_values("cell")) != train | test:
        raise ValueError("Incomplete alignment")
    for cell, part in alignment.groupby(level="cell"):
        raw = part.raw.to_numpy()
        if raw.min() < 0 or not np.isfinite(raw).all() or not (np.diff(raw) > 0).all():
            raise ValueError(f"Invalid order for {cell}")
    for path, cells in [(trial.REFERENCE / "validation.csv.gz", train), (trial.TEST_LABELS, test)]:
        reference = trial.load_table(path)
        keys = alignment.index[alignment.index.get_level_values("cell").isin(cells)]
        pd.testing.assert_index_equal(keys.sort_values(), reference.index.sort_values())
        if not (np.isfinite(reference.target) & (reference.target > 0)).all():
            raise ValueError(f"Invalid SoH in {path.name}")


def replay(output=None):
    """Use a temporary folder for checks. Never overwrite the published scores."""
    from recharge.verification import verify_outputs

    with TemporaryDirectory() as tmp:
        folder = Path(tmp) if output is None else Path(output)
        if folder.resolve() == trial.RESULTS.resolve():
            raise ValueError("Choose a separate output directory")
        folder.mkdir(parents=True, exist_ok=True)
        verify_inputs()
        trial.evaluate(trial.RESULTS, folder)
        summary, intervals = compare_to_chargegate(
            pd.read_csv(folder / "cells.csv"), pd.read_csv(trial.RESULTS / "chargegate.csv")
        )
        summary.to_csv(folder / "comparison.csv")
        intervals.to_csv(folder / "intervals.csv", index=False)
        verify_outputs(folder, trial.RESULTS, ["cells.csv", "summary.csv", "comparison.csv", "intervals.csv"])
