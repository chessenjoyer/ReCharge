"""Reconcile saved predictions and matched comparisons across research protocols."""

import hashlib
import json
import math
import re

from soh.constants import SUPERVISOR_REPORT_NAME

from soh.release.check_common import REPO, ROOT, SCOPES, equal, read_rows, verify
from soh.release.check_documents import check_supervisor_report
from soh.release.check_peng import check_peng_stacking
from soh.release.summary import read_replay_recipes


def check_final_replay(final):
    replay = ROOT / "final_replay"
    _check_liu_replay(replay, final)
    _check_yohannes_replay(replay)


def _check_liu_replay(replay, final):
    liu = read_rows(replay / "liu.csv")
    observed = read_replay_recipes()
    refit = {"XJTU_B3", "TJU_B2", "TJU_B3", "MIT", "HUST"}
    for run, published, reference in zip(liu, observed, final, strict=True):
        label = run["label"]
        verify(label == published["label"] == reference["label"], "Liu final replay order differs")
        verify(int(run["test_batteries"]) == published["test_cells"]
               and int(run["matched_cycles"]) == published["matched_rows"]
               and int(run["scored_cycles"]) == published["matched_rows"] - published["test_cells"] + 1,
               f"{label}: Liu final replay test coverage differs")
        verify(run["recipe"] == published["recipe"] and int(run["model_count"]) == published["model_count"],
               f"{label}: Liu final replay model differs")
        expected_mode = "fixed_recipe_refit" if label in refit else "frozen_predictions"
        verify(run["replay_mode"] == expected_mode and re.fullmatch(r"[0-9a-f]{64}", run["selection_sha256"]),
               f"{label}: missing replay provenance")
        for metric in SCOPES:
            measured = float(run[f"recharge_{metric}"])
            paper = float(run[f"paper_{metric}"])
            workbook = float(run[f"workbook_{metric}"])
            checkpoint = float(run[f"checkpoint_{metric}"])
            verify(math.isclose(measured, published[metric], abs_tol=1e-6, rel_tol=0)
                   and equal(paper, published[f"paper_{metric}"])
                   and equal(workbook, reference[f"exact_paper_{metric}"])
                   and math.isfinite(checkpoint) and checkpoint > 0
                   and equal(100 * (1 - measured / paper), run[f"improvement_{metric}_pct"]),
                   f"{label}: invalid {metric} in final replay")


def _check_yohannes_replay(replay):
    lock = (replay / "yohannes_selection.json").read_bytes()
    selection = json.loads(lock)
    prior = json.loads((ROOT / "pi_ekan/ncm_regime_selection.json").read_bytes())
    for field in ("train_cells", "validation_cells", "test_cells", "test_rows", "checkpoint_sha256",
                  "specialist_3c"):
        verify(selection[field] == prior[field], f"NCM replay differs on {field}")
    digest = hashlib.sha256(lock).hexdigest()
    observed_ncm = read_rows(replay / "yohannes.csv")
    expected_ncm = read_rows(ROOT / "pi_ekan/ncm_regime_comparison.csv")
    for run, published in zip(observed_ncm, expected_ncm, strict=True):
        verify(all(run[field] == published[field] for field in ("model", "regime", "test_cells", "test_rows"))
               and run["locked_sha256"] == digest
               and all(math.isclose(float(run[m]), float(published[m]), abs_tol=1e-6, rel_tol=0)
                       for m in SCOPES), "NCM final replay differs")
    fresh = read_rows(replay / "yohannes_refit.csv")
    verify({r["seed"] for r in fresh} == {"43", "44", "52"} and len(fresh) == 3,
           "NCM replay must retrain all three selected Transformer seeds")
    for run in fresh:
        verify(0 <= float(run["max_prediction_delta"]) <= 1e-6
               and all(math.isclose(float(run[f"archive_{m}"]), float(run[f"refit_{m}"]),
                                    abs_tol=1e-6, rel_tol=0) for m in SCOPES),
               f"NCM Transformer seed {run['seed']} differs")


def check_full_run():
    directory = ROOT / "full_suite"
    check_peng_stacking(directory)
    _check_matched_modes(directory)
    _check_author_comparisons(directory)
    _check_pgkan()
    check_supervisor_report(REPO / "benchmarks/reports" / SUPERVISOR_REPORT_NAME, REPO)


def _check_matched_modes(directory):
    matched = read_rows(directory / "matched_modes.csv")
    verify(len({(r["group"], r["mode"], r["role"]) for r in matched}) == len(matched) == 66,
           "Missing or duplicate paired refit")
    by_group = {}
    for row in matched:
        by_group.setdefault(row["group"], set()).add((int(row["test_cells"]), int(row["scored_rows"])))
    verify(len(by_group) == 11 and all(len(counts) == 1 for counts in by_group.values()),
           "Different populations across matched modes")
    makeups = read_rows(ROOT / "yohannes_chemistries/summary.csv")
    verify(len(makeups) == len({(r["dataset"], r["mode"]) for r in makeups}) == 24,
           "Yohannes requires eight chemistries and three operating points")
    archive = read_rows(ROOT / "yohannes_chemistries/matched_offline.csv")
    verify(len(archive) == len({r["dataset"] for r in archive}) == 8 and all(
        r["exact_test_labels"] == "True" and float(r["max_abs_checkpoint_diff"]) < 3e-6 for r in archive
    ), "Yohannes archive inputs or predictions differ")
    controls = read_rows(directory / "controls.csv")
    verify({r["control"] for r in controls} == {"scaler","original","causal","penalty","views","liu","yohannes"} and
           len(controls) == 7, "Missing fixed control")
    for r in controls:
        within = max(float(r["max_rmse_change_pp"]), float(r["max_mape_change_pct"])) <= 1e-6
        verify(str(within) == r["reproduced_within_1e_6"], "Control drift flag inconsistent with measured drift")


def _check_author_comparisons(directory):
    originals = read_rows(ROOT / "author_refit/metrics.csv")
    verify(len(originals) == len({(r["author"], r["group"]) for r in originals}) == 26 and
           all(int(r["seed"]) == 42 and 1 <= int(r["best_epoch"]) <= int(r["epochs"]) for r in originals),
           "Incomplete or inconsistent original refits")
    wang = read_rows(ROOT / "author_refit/wang_archive_runs.csv")
    verify(len(wang) == len({(r["group"], int(r["experiment"])) for r in wang}) == 110, "Incomplete Wang archive")
    tabs = read_rows(ROOT / "peng_tabm/summary.csv")
    verify(len(tabs) == len({(r["unit"], r["model"]) for r in tabs}) == 77, "Incomplete TabM comparison")
    plans = {r["unit"]: r for r in json.loads((ROOT / "peng_tabm/weights.json").read_bytes())}
    comparators = read_rows(directory / "online_authors.csv")
    groups = {r["group"] for r in originals if r["author"] == "liu"}
    verify(len(comparators) == 33 and {(r["group"], r["author"]) for r in comparators}
           == {(g, a) for g in groups for a in ("liu", "wang", "pgkan")}, "Incomplete author comparison")
    for row in comparators:
        plan = plans[row["online_unit"]]
        verify(row["online_model"] == "new_cell_bagged" and json.loads(row["online_weights"]) == plan["cell_bagged"],
               "Mismatched ensemble in author comparison")
        reasons = {reason for present, reason in (
            (row["same_test_cells"] != "True", "different_full_test_rosters"),
            (int(row["test_cells_in_development"]) > 0, "test_cell_in_own_development"),
            (int(row["online_test_cells_in_author_development"]) > 0 or
             int(row["author_test_cells_in_online_development"]) > 0, "opposite_test_cells_used_for_development"),
            (int(row["shared_rows"]) == 0, "no_common_cycles"),
            (int(row["target_mismatches"]) > 0, "different_soh_targets")) if present}
        shared = not reasons
        verify(row["cell_identity"] == "dataset_relative_csv_path" and row["scored"] == str(shared)
               and set(filter(None, row["exclusion_reason"].split(";"))) == reasons,
               "Author comparison has inconsistent test rosters or target coverage")
        for metric in ("rmse_pp", "mape_pct"):
            for method in ("author", "online"):
                value = row[method + "_" + metric]
                verify((math.isfinite(float(value)) and float(value) >= 0) if shared else not value,
                       "Unexpected metric on author comparison")


def _check_pgkan():
    pooled = read_rows(ROOT / "author_refit/pgkan_online.csv")
    verify(len(pooled) == 4 and {r["group"] for r in pooled} == {"XJTU", "TJU", "MIT", "HUST"},
           "Incomplete pooled PGKAN comparison")
    for row in pooled:
        verify(0 < int(row["matched_cycles"]) <= int(row["all_csv_cycles"]), "Invalid PGKAN coverage")
        for key, metric in (("rmse", "rmse_pp"), ("mape", "mape_pct")):
            change = 100 * (1 - float(row["online_" + metric]) / float(row["author_" + metric]))
            verify(equal(change, row["gain_" + key + "_pct"]), "Incorrect PGKAN percentage change")
