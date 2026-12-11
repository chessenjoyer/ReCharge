"""Select Peng ensembles on validation scores, then evaluate the frozen choices."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from soh.peng.evaluation import paired_intervals
from soh.peng.protocol import locked

METHODS = (
    "peng_conditional_blend", "peng_innovation_filter", "peng_charge_partition",
    "peng_robust_boost", "peng_within_cell", "peng_health_marker", "peng_increment_observer",
    "peng_cell_mixup",
)
METRICS = ["rmse_pp", "mape_pct"]
CURRENT = ["val_current_" + k for k in METRICS]
SELECTED = ["val_selected_" + k for k in METRICS]
KEY = ["group", "seed", "cell"]


def _check_errors(errors, message):
    if not np.isfinite(errors).all().all() or (errors < 0).any().any():
        raise ValueError(message)


def _candidate(root, method, reference):
    folder = root / method
    columns = ["group", *CURRENT, *SELECTED, "block", "gate", "strength"]
    scores = pd.read_csv(folder / "validation_summary.csv", usecols=lambda name: name in columns)
    scores = scores.set_index("group", verify_integrity=True)
    configs = json.loads((folder / "plans.json").read_bytes())
    if not isinstance(configs, dict) or set(reference.index) != set(scores.index) or set(configs) != set(scores.index):
        raise ValueError(f"{method}: validation groups differ")
    if not all(isinstance(cfg, dict) and cfg for cfg in configs.values()):
        raise ValueError(f"{method}: missing model configuration")
    scores = scores.loc[reference.index]
    for key in scores.columns.difference(CURRENT + SELECTED):
        if any(configs[g].get(key) != value for g, value in scores[key].items()):
            raise ValueError(f"{method}: {key} differs from validation configuration")
    if not np.allclose(scores[CURRENT], reference, rtol=0, atol=1e-8):
        raise ValueError(f"{method}: different validation baseline")
    _check_errors(scores[SELECTED], f"{method}: invalid candidate scores")
    gains = 1. - scores[SELECTED].to_numpy() / reference.to_numpy()
    return scores.assign(method=method, min_gain=gains.min(axis=1)), configs


def _validation(root, methods):
    """Choose the largest improvement of the worse metric, retaining earlier choices on ties."""
    if not methods or any(not isinstance(m, str) or m in ("", "..", "current") or Path(m).name != m for m in methods):
        raise ValueError("Invalid candidate method")
    if len(set(methods)) != len(methods):
        raise ValueError("Expected distinct candidate methods")
    baseline = pd.read_csv(root / "peng_cnn_blend/by_group_validation.csv").set_index("group", verify_integrity=True)
    reference = baseline[["selected_val_rmse", "selected_val_mape"]].set_axis(CURRENT, axis=1)
    _check_errors(reference, "Invalid reference validation scores")
    if len(reference) != 11 or reference.index.hasnans or (reference == 0).any().any():
        raise ValueError("Invalid reference validation scores")
    plan = {group: {"method": "current", "config": {}} for group in reference.index}
    best = pd.Series(0., index=reference.index)
    summary = reference.assign(method="current")
    summary[SELECTED] = reference.to_numpy()
    candidates = []
    for method in methods:
        scores, configs = _candidate(root, method, reference)
        candidates.append(scores.reset_index())
        improved = scores.min_gain > best + 1e-9
        best.loc[improved] = scores.loc[improved, "min_gain"]
        summary.loc[improved, "method"] = method
        summary.loc[improved, SELECTED] = scores.loc[improved, SELECTED]
        for group in scores.index[improved]:
            plan[group] = {"method": method, "config": configs[group]}
    return plan, pd.concat(candidates, ignore_index=True), summary


def select(root, out, methods=METHODS):
    """Read development files only. Save the candidate order for custom experiments."""
    methods = tuple(methods)
    plan, candidates, summary = _validation(root, methods)
    if methods == METHODS and (out / "methods.json").exists():
        raise ValueError("Protocol changed: this directory contains a custom experiment")
    locked(out / "plans.json", plan)
    if methods != METHODS:
        locked(out / "methods.json", methods)
    candidates.to_csv(out / "validation_candidates.csv", index=False)
    summary.to_csv(out / "validation_summary.csv")


def _locked_validation(root, out):
    """Verify all choices against the development data before opening any test files."""
    plan = json.loads((out / "plans.json").read_bytes())
    summary = pd.read_csv(out / "validation_summary.csv").set_index("group", verify_integrity=True)
    if not isinstance(plan, dict) or set(plan) != set(summary.index) or len(plan) != 11:
        raise ValueError("Incomplete locked group plan")
    if not all(isinstance(item, dict) and set(item) == {"method", "config"} for item in plan.values()):
        raise ValueError("Incomplete locked model configuration")
    if "method" not in summary or any(plan[g]["method"] != method for g, method in summary.method.items()):
        raise ValueError("Validation summary and locked plan differ")
    menu = out / "methods.json"
    methods = json.loads(menu.read_bytes()) if menu.exists() else METHODS
    expected, candidates, validation = _validation(root, methods)
    if plan != expected:
        raise ValueError("Changed frozen model configuration or validation winner")
    if not (out / "validation_candidates.csv").is_file():
        raise ValueError("Missing validation candidates")
    saved = pd.read_csv(out / "validation_candidates.csv")
    try:
        pd.testing.assert_frame_equal(saved, candidates, check_exact=False, rtol=0, atol=1e-14)
        pd.testing.assert_frame_equal(summary, validation, check_exact=False, rtol=0, atol=1e-14)
    except AssertionError as error:
        raise ValueError("Saved scores differ from validation inputs") from error
    return summary


def load_test_baseline(root):
    """Match every seed to Peng's raw, seed-0 archive roster and retained cycle counts."""
    roster = pd.read_csv(root / "selections/peng_test_roster.csv").set_index(["group", "cell"], verify_integrity=True)
    if len(roster) != 82 or roster.rows.sum() != 68119 or (roster.rows <= 0).any():
        raise ValueError("Invalid reference test roster")
    expected = pd.concat([roster.rows] * 5, keys=range(5), names=["seed"]).reorder_levels(KEY).sort_index()
    baseline = pd.read_csv(root / "peng_cnn_blend/by_cell.csv").query("method == 'selected'")
    base = baseline.set_index(KEY, verify_integrity=True)[["rows", *METRICS]].sort_index()
    if not base.rows.equals(expected):
        raise ValueError("Test batteries, seeds or cycle counts differ from Peng's archive")
    _check_errors(base[METRICS], "Invalid baseline test scores")
    return base


def _test_errors(root, method, reference):
    raw = pd.read_csv(root / method / "test_cells.csv")
    role = "model" if "model" in raw else "method"
    groups = reference.index.get_level_values("group")
    sample = raw[raw.group.isin(groups)].set_index(KEY).sort_index()
    previous = sample[sample[role].isin(["current", "baseline"])]
    selected = sample[sample[role] == "selected"]
    for scores in (previous, selected):
        if not scores.index.equals(reference.index) or not scores.rows.equals(reference.rows):
            raise ValueError(f"Different test keys or cycle counts: {method}")
    if not np.allclose(previous[METRICS], reference[METRICS], rtol=0, atol=2e-6):
        raise ValueError(f"Different test baseline: {method}")
    _check_errors(selected[METRICS], f"Invalid test scores: {method}")
    return selected[METRICS]


def _test_cells(root, summary):
    base = load_test_baseline(root)
    groups = base.index.get_level_values("group")
    if set(summary.index) != set(groups):
        raise ValueError("Incomplete locked group plan")
    results = base.copy()
    for method, block in summary.groupby("method"):
        if method != "current":
            selected = _test_errors(root, method, base.loc[groups.isin(block.index)])
            results.loc[selected.index, METRICS] = selected
    return pd.concat([base.assign(model="current"), results.assign(model="selected")]).reset_index()


def score(root, out):
    """Average cells within a seed, then take the median over seeds for each group."""
    summary = _locked_validation(root, out)
    cells = _test_cells(root, summary)
    seeds = cells.groupby(["group", "seed", "model"])[METRICS].mean()
    test = seeds.groupby(["group", "model"]).median()
    for role in ("current", "selected"):
        summary = summary.join(test.xs(role, level="model").add_prefix(f"test_{role}_"), validate="one_to_one")
    paper = pd.read_csv(root / "selections/published_peng.csv").set_index("group", verify_integrity=True)
    if set(paper.index) != set(summary.index) or paper.model.isna().any():
        raise ValueError("Incomplete Peng paper reference")
    _check_errors(paper[["rmse_pp"]], "Invalid published Peng RMSE")
    comparison = summary.join(paper[["model", "rmse_pp"]].add_prefix("paper_"), validate="one_to_one")
    intervals = paired_intervals(cells.rename(columns={"group": "unit"}), models=("selected",), reference="current")
    cells.to_csv(out / "test_cells.csv", index=False)
    seeds.to_csv(out / "test_by_seed.csv")
    comparison.to_csv(out / "comparison.csv")
    intervals.to_csv(out / "paired_intervals.csv", index=False)
