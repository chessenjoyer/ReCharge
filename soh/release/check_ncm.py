"""Check Yohannes' NCM split, author archive, model selection and per-cell scores."""

import hashlib
import json
import math
import re

from soh.release.check_common import EPSILON, MODEL_LIMIT, ROOT, SCOPES, equal, read_rows, verify


def check_ncm():
    root = ROOT / "pi_ekan"
    selection = json.loads((root / "ncm_refresh_selection.json").read_text(encoding="utf-8"))
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    for part, count in (("train", 19), ("validation", 5), ("test", 6)):
        key = f"{part}_cells"
        verify(selection[key] == protocol[key] and len(set(protocol[key])) == count, f"NCM {part} mismatch")
    roles = [cell for part in ("train", "validation", "test") for cell in protocol[f"{part}_cells"]]
    verify(len(set(roles)) == len(roles), "NCM cells overlap between splits")
    verify("R2.5_battery-3" not in roles, "NCM includes the PS-BO reference battery in a split")
    verify(protocol["test_rows"] == 2536 and protocol["author_label_parity_runs"] == 10, "NCM archive changed")
    _check_archive(root, protocol)
    baseline = _check_refresh(root, selection)
    _check_full_history(root, protocol, baseline)
    _check_smoothing(root, protocol)
    _check_compact(root, protocol, baseline)


def _check_archive(root, protocol):
    archive = read_rows(root / "article_runs.csv")
    for model in ("PI-EKAN", "EKAN"):
        runs = [row for row in archive if row["model"] == model]
        verify(sorted(int(row["run"]) for row in runs) == list(range(1, 11)), f"NCM {model}: wrong archive runs")
        verify(all(int(row["rows"]) == protocol["test_rows"] and row["exact_paired_labels"] == "True"
                   and row["same_test_cells"] == "True" for row in runs), f"NCM {model}: test parity differs")
        if model == "PI-EKAN":
            article_means = {m: math.fsum(float(row[m]) for row in runs) / len(runs) for m in SCOPES}
            verify(round(article_means["rmse"], 3) == 0.715 and round(article_means["mape"], 3) == 0.594,
                   "NCM archive run means differ from the reported PI-EKAN scores")


def _validation_winner(plan, label):
    """Choose the smallest worst-case ratio to the best score on each metric."""
    scores = plan["validation"]
    weights = plan["weights"]
    verify(set(weights) <= set(scores) and all(0 <= w <= 1 for w in weights.values())
           and equal(sum(weights.values()), 1), f"NCM {label} blend weights invalid")
    floors = {m: min(score[m] for score in scores.values()) for m in SCOPES}
    return min(scores, key=lambda name: max(scores[name][m] / floors[m] for m in SCOPES))


def _check_refresh(root, selection):
    results = read_rows(root / "ncm_refresh_comparison.csv")
    for track, detail in selection["tracks"].items():
        best = _validation_winner(detail, track)
        published = [row["model"] for row in results if row["track"] == track and row["selection"] == "validation_best"]
        verify(detail["best"] == best and published == [best], f"NCM {track} validation selection differs")
    baseline = {row["model"]: row for row in read_rows(root / "metrics_ensembles.csv")}
    for row in results:
        for metric in SCOPES:
            value = float(row[metric])
            verify(math.isfinite(value) and value > 0, f"Invalid NCM {metric} for {row['model']}")
            if row["track"] == "author_archive":
                verify(math.isclose(value, float(baseline[row["model"]][metric]), abs_tol=1e-6, rel_tol=0),
                       f"NCM archive recomputation changed {metric} for {row['model']}")
    return baseline


def _check_full_history(root, protocol, baseline):
    full = json.loads((root / "ncm_full_history_selection.json").read_text(encoding="utf-8"))
    verify(full["input_history"] == "full_record" and full["test_rows"] == protocol["test_rows"],
           "NCM full-history protocol or test size differs")
    for part in ("train", "validation", "test"):
        key = f"{part}_cells"
        verify(full[key] == protocol[key], f"NCM full-history {part} cells differ")
    verify(full["seeds"] == protocol["seeds"], "NCM full-history seed set differs")
    for name, model in full["models"].items():
        verify([item["seed"] for item in model["training"]] == full["seeds"],
               f"Incomplete NCM training records for {name}")
    best = _validation_winner(full, "full-history")
    results = read_rows(root / "ncm_full_history_comparison.csv")
    verify(full["best"] == best and [r["model"] for r in results if r["selection"] == "validation_best"] == [best],
           "NCM full-history selection differs")
    for row in results:
        for metric in SCOPES:
            value = float(row[metric])
            verify(math.isfinite(value) and value > 0, f"Invalid NCM full-history {metric} for {row['model']}")
            if row["selection"] == "author_archive":
                verify(math.isclose(value, float(baseline[row["model"]][metric]), abs_tol=1e-6, rel_tol=0),
                       f"NCM full-history recomputation changed {metric} for {row['model']}")


def _check_smoothing(root, protocol):
    smooth = json.loads((root / "ncm_record_smoothing_selection.json").read_text(encoding="utf-8"))
    verify(smooth["input_history"] == "full_record" and smooth["test_rows"] == protocol["test_rows"],
           "NCM whole-record smoothing protocol differs")
    for part in ("validation", "test"):
        key = f"{part}_cells"
        verify(smooth[key] == protocol[key], f"NCM whole-record smoothing {part} cells differ")
    weights = smooth["weights"]
    verify(set(weights) == set(smooth["models"]) and equal(sum(weights.values()), 1)
           and all(0 <= weight <= 1 for weight in weights.values()), "Invalid smoothing blend weights")


def _check_compact(root, protocol, baseline):
    payload = (root / "ncm_compact_selection.json").read_bytes()
    compact = json.loads(payload)
    digest = hashlib.sha256(payload).hexdigest()
    verify(compact["max_models"] == MODEL_LIMIT and compact["test_rows"] == protocol["test_rows"],
           "NCM compact budget or test count differs")
    for part in ("train", "validation", "test"):
        key = f"{part}_cells"
        verify(compact[key] == protocol[key], f"NCM compact {part} cells differ")
    results = read_rows(root / "ncm_compact_comparison.csv")
    verify(len(results) == len(compact["recipes"]) and {row["recipe"] for row in results} == set(compact["recipes"]),
           "NCM compact recipes differ")
    checkpoints = set()
    for row in results:
        verify(row["locked_sha256"] == digest, f"{row['recipe']}: NCM selection lock changed")
        recipe = compact["recipes"][row["recipe"]]
        weights = recipe["weights"]
        verify(1 <= len(weights) == recipe["models"] == int(row["models"]) <= MODEL_LIMIT,
               f"{row['recipe']}: NCM compact budget exceeded")
        verify(all(0 < w <= 1 for w in weights.values()) and equal(sum(weights.values()), 1),
               f"{row['recipe']}: invalid compact weights")
        verify(all(math.isfinite(float(row[m])) and float(row[m]) > 0 for m in SCOPES),
               f"{row['recipe']}: invalid compact metrics")
        checkpoints.update(name for name in weights if " seed " in name)
    hashes = compact["checkpoint_sha256"]
    verify(set(hashes) == checkpoints and all(re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes.values()),
           "NCM compact checkpoint hashes differ")
    profile = compact["recipes"]["profile_blend"]["weights"]
    verify(profile["ProfileCurveNeighbor3 + past11"] >= compact["profile_min_weight"] - EPSILON,
           "NCM compact blend lost the full-profile branch")

    validate_regime_comparison(root, protocol, compact, digest, baseline, {row["recipe"]: row for row in results})


def validate_regime_comparison(root, protocol, compact, compact_digest, baseline, compact_results):
    payload = (root / "ncm_regime_selection.json").read_bytes()
    lock = json.loads(payload)
    digest = hashlib.sha256(payload).hexdigest()
    verify(lock["source_compact_sha256"] == compact_digest and lock["test_rows"] == protocol["test_rows"],
           "NCM regime comparison differs from the compact benchmark")
    for part in ("train", "validation", "test"):
        key = f"{part}_cells"
        verify(lock[key] == protocol[key], f"NCM regime comparison {part} cells differ")
    specialist = lock["specialist_3c"]
    members = set(specialist["smooth_weights"]) | set(specialist["other_weights"])
    for spec, source in (("smooth_weights", "smooth_record"), ("other_weights", "profile_blend")):
        verify(specialist[spec] == compact["recipes"][source]["weights"],
               f"NCM 3C specialist source weights differ for {spec}")
    verify(lock["checkpoint_sha256"] == {name: compact["checkpoint_sha256"][name] for name in members
                                         if " seed " in name}, "NCM 3C specialist checkpoint hashes differ")
    if specialist["selected"] != "none":
        members.add("3C residual Ridge")
    verify(members == set(specialist["portfolio"]) and len(members) <= lock["max_models"] == MODEL_LIMIT,
           "NCM 3C specialist exceeds the shared model budget")
    verify(specialist["train_cells"] == sorted(cell for cell in lock["train_cells"] if cell.startswith("3C_")),
           "NCM 3C specialist trained on unexpected batteries")
    reference = specialist["validation"]["none"]
    chosen = min(specialist["validation"], key=lambda name: sum(
        specialist["validation"][name][m] / reference[m] for m in SCOPES))
    verify(specialist["selected"] == chosen, "NCM 3C specialist does not match the validation choice")

    results = read_rows(root / "ncm_regime_comparison.csv")
    indexed = {(row["model"], row["regime"]): row for row in results}
    sizes = {"2C": (2, 809), "3C": (2, 572), "R2.5": (2, 1155), "NCM": (6, 2536)}
    models = ("ReCharge 3C specialist", "ReCharge regime", "ReCharge compact", "PI-EKAN", "EKAN")
    verify(len(results) == len(indexed) and set(indexed) == {(m, r) for m in models for r in sizes},
           "Invalid NCM regime result grid")
    cell_scores = read_rows(root / "ncm_regime_per_cell.csv")
    by_cell = {(row["model"], row["cell"]): row for row in cell_scores}
    test_cells = protocol["test_cells"]
    verify(len(cell_scores) == len(by_cell) and set(by_cell) == {(m, c) for m in models for c in test_cells},
           "Invalid NCM per-cell result grid")
    for cell in test_cells:
        counts = {int(by_cell[model, cell]["test_rows"]) for model in models}
        verify(len(counts) == 1 and min(counts) > 0, f"{cell}: different test rows across models")
    for row in cell_scores:
        verify(row["locked_sha256"] == digest, f"{row['cell']}: wrong NCM per-cell selection lock")
        verify(all(math.isfinite(float(row[m])) and float(row[m]) >= 0 for m in ("mae", *SCOPES)),
               f"{row['cell']}: invalid per-cell errors")

    for model in models:
        for regime, (count, total) in sizes.items():
            row = indexed[model, regime]
            cells = [by_cell[model, c] for c in test_cells if regime == "NCM" or c.startswith(regime + "_")]
            verify(row["locked_sha256"] == digest and (
                int(row["test_cells"]), int(row["test_rows"])) == (count, total),
                f"{model}: NCM regime lock or row count differs")
            verify(len(cells) == count and sum(int(c["test_rows"]) for c in cells) == total,
                   f"{model}: NCM {regime} per-cell row count differs")
            mean_square = sum(int(c["test_rows"]) * float(c["rmse"]) ** 2 for c in cells) / total
            verify(equal(math.sqrt(mean_square), row["rmse"]), f"{model}: NCM {regime} RMSE differs by cell")
            for metric in ("mae", "mape"):
                pooled = sum(int(c["test_rows"]) * float(c[metric]) for c in cells) / total
                verify(equal(pooled, row[metric]), f"{model}: NCM {regime} {metric} differs by cell")
    for model, ref in (("PI-EKAN", baseline["PI-EKAN (author archive)"]),
                       ("EKAN", baseline["EKAN (author archive)"]),
                       ("ReCharge compact", compact_results["profile_blend"])):
        verify(all(math.isclose(float(indexed[model, "NCM"][m]), float(ref[m]), abs_tol=1e-6, rel_tol=0)
                   for m in SCOPES), f"{model}: regime report did not reproduce its baseline")
