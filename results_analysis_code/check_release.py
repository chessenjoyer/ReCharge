"""Check committed benchmark artifacts without model weights or raw data."""

import ast
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from zipfile import ZipFile

from summarize import (
    MODEL_LIMIT, ROOT, ncm_liu_reference_lines, ncm_regime_lines, pi_ekan_lines, read_best_observed, read_final,
    table71_lines,
)


REPO = ROOT.parent
SCOPES = ("rmse", "mape")
EPSILON = 1e-12


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def equal(left, right):
    return math.isclose(float(left), float(right), rel_tol=0, abs_tol=EPSILON)


def check_comparison(final):
    prior_rows = read_rows(ROOT / "neural_benchmark" / "same_features.csv")
    prior = {row["label"]: row for row in prior_rows}
    verify(len(final) == len(prior_rows) == len(prior) == 11, "Wrong cohort count")
    verify([row["label"] for row in final] == list(prior), "Wrong cohort labels or order")
    minima = {}
    for row in read_rows(ROOT / "published_table71.csv"):
        key = (row["dataset"], row["group"], row["metric"].lower())
        minima[key] = min(minima.get(key, math.inf), float(row["converted_value"]))
    fresh = {(r["run"], r["label"]): r for r in read_rows(ROOT / "full_history" / "selected_results.csv")}
    guard_dir = ROOT / "history_guard"
    guard = {r["label"]: r for r in read_rows(guard_dir / "smoothing_candidates.csv") if r["recipe"] == "selected_smoothing"}
    seen_dev, seen_test = set(), set()
    splits = json.loads((ROOT / "full_history" / "folds.json").read_text(encoding="utf-8"))
    verify(set(splits) == set(prior), "Unexpected cohorts in the split inventory")
    for row in final:
        label = row["label"]
        old = prior[label]
        source = row["source"]
        if source == "previous_full_history":
            original = old
            verify(old["track"] == "Полная история", f"{label}: expected full history")
        elif source == "history_guard":
            original = guard[label]
            payload = (guard_dir / f"{label}_selection.json").read_bytes()
            lock = json.loads(payload)
            verify(hashlib.sha256(payload).hexdigest() == row["locked_sha256"], f"{label}: smoothing lock changed")
            verify(lock["folds"] == splits[label]["validation_folds"], f"{label}: smoothing folds changed")
            verify(lock["guard_policy_chosen_after_exploration"], f"{label}: missing selection provenance")
        else:
            original = fresh[source, label]
        verify(row["locked_sha256"] == original["locked_sha256"], f"{label}: result provenance mismatch")
        for count in ("test_cells", "matched_rows"):
            verify(row[count] == old[count] == original[count], f"{label}: inconsistent {count}")
        below, improved, preserved = True, True, True
        for metric in SCOPES:
            new = float(row[f"new_{metric}"])
            previous = float(row[f"previous_{metric}"])
            paper = float(row[f"paper_{metric}"])
            exact = float(row[f"exact_paper_{metric}"])
            verify(math.isfinite(new) and new >= 0, f"{label}: invalid {metric}")
            verify(equal(new, original[f"author_{metric}"]), f"{label}: {metric} differs from source experiment")
            verify(equal(previous, old[f"author_{metric}"]), f"{label}: previous {metric} differs")
            verify(equal(paper, minima[old["dataset"], old["group"], metric]), f"{label}: article minimum differs")
            verify(equal(exact, old[f"workbook_{metric}"]), f"{label}: exact article minimum differs")
            for reference, threshold in (("paper", paper), ("previous", previous)):
                gain = row[f"improvement_against_{reference}_{metric}_pct"]
                verify(equal(gain, 100 * (1 - new / threshold)), f"{label}: wrong {metric} change")
            below &= new < min(paper, exact)
            preserved &= new <= previous + EPSILON
            improved &= new < previous - EPSILON
        for column, correct in (("both_below_paper", below), ("both_at_least_previous", preserved),
                                ("both_better_previous", improved), ("meets_proposed_criterion", below and preserved)):
            verify(row[column] == str(correct), f"{label}: incorrect {column}")
        dev = splits[label]["validation_folds"]
        test = splits[label]["test_cells"]
        verify(set(dev.values()) == {1, 2, 3} and len(set(test)) == len(test) == int(row["test_cells"]),
               f"{label}: invalid folds or test count")
        verify(set(dev).isdisjoint(test), f"{label}: test battery appears in development folds")
        verify((set(dev) | set(test)).isdisjoint(seen_dev | seen_test), f"{label}: duplicate battery across cohorts")
        seen_dev.update(dev)
        seen_test.update(test)
    return len(seen_dev), len(seen_test)


def check_ncm():
    root = ROOT / "pi_ekan"
    selection = json.loads((root / "ncm_refresh_selection.json").read_text(encoding="utf-8"))
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    for part, count in (("train", 19), ("validation", 5), ("test", 6)):
        key = f"{part}_cells"
        verify(selection[key] == protocol[key] and len(set(protocol[key])) == count, f"NCM {part} mismatch")
    roles = [cell for part in ("train", "validation", "test") for cell in protocol[f"{part}_cells"]]
    verify(len(set(roles)) == len(roles), "NCM cells overlap between splits")
    verify(protocol["test_rows"] == 2536 and protocol["author_label_parity_runs"] == 10, "NCM archive changed")
    results = read_rows(root / "ncm_refresh_comparison.csv")
    for track, detail in selection["tracks"].items():
        scores = detail["validation"]
        weights = detail["weights"]
        verify(set(weights) <= set(scores) and all(0 <= w <= 1 for w in weights.values())
               and equal(sum(weights.values()), 1), f"NCM {track} blend weights invalid")
        floors = {m: min(score[m] for score in scores.values()) for m in SCOPES}
        best = min(scores, key=lambda name: max(scores[name][m] / floors[m] for m in SCOPES))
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
    scores = full["validation"]
    weights = full["weights"]
    verify(set(weights) <= set(scores) and all(0 <= w <= 1 for w in weights.values())
           and equal(sum(weights.values()), 1), "NCM full-history blend weights invalid")
    floors = {m: min(score[m] for score in scores.values()) for m in SCOPES}
    best = min(scores, key=lambda name: max(scores[name][m] / floors[m] for m in SCOPES))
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

    smooth = json.loads((root / "ncm_record_smoothing_selection.json").read_text(encoding="utf-8"))
    verify(smooth["input_history"] == "full_record" and smooth["test_rows"] == protocol["test_rows"],
           "NCM whole-record smoothing protocol differs")
    for part in ("validation", "test"):
        key = f"{part}_cells"
        verify(smooth[key] == protocol[key], f"NCM whole-record smoothing {part} cells differ")
    weights = smooth["weights"]
    verify(set(weights) == set(smooth["models"]) and equal(sum(weights.values()), 1)
           and all(0 <= weight <= 1 for weight in weights.values()), "Invalid smoothing blend weights")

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

    validate_regime_comparison(root, protocol, digest, baseline, {row["recipe"]: row for row in results})


def validate_regime_comparison(root, protocol, compact_digest, baseline, compact_results):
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
    verify(len(results) == len(indexed) == len(models) * len(sizes), "Invalid NCM regime result count")
    for model in models:
        components = [indexed[model, regime] for regime in ("2C", "3C", "R2.5")]
        combined = indexed[model, "NCM"]
        for row in [*components, combined]:
            verify(row["locked_sha256"] == digest and (
                int(row["test_cells"]), int(row["test_rows"])) == sizes[row["regime"]],
                f"{model}: NCM regime lock or row count differs")
        total = int(combined["test_rows"])
        rmse = math.sqrt(sum(int(row["test_rows"]) * float(row["rmse"]) ** 2 for row in components) / total)
        mape = sum(int(row["test_rows"]) * float(row["mape"]) for row in components) / total
        verify(equal(rmse, combined["rmse"]) and equal(mape, combined["mape"]),
               f"{model}: NCM pooled errors differ from per-regime errors")
    for model, ref in (("PI-EKAN", baseline["PI-EKAN (author archive)"]),
                       ("EKAN", baseline["EKAN (author archive)"]),
                       ("ReCharge compact", compact_results["profile_blend"])):
        verify(all(math.isclose(float(indexed[model, "NCM"][m]), float(ref[m]), abs_tol=1e-6, rel_tol=0)
                   for m in SCOPES), f"{model}: regime report did not reproduce its baseline")


def check_liu_compact():
    root = ROOT / "full_history" / "compact_five"
    folds = json.loads((ROOT / "full_history" / "folds.json").read_text(encoding="utf-8"))
    teachers = json.loads((ROOT / "full_history" / "displayed_recipe_components.json").read_text(encoding="utf-8"))
    for row in read_rows(root / "comparison.csv"):
        label = row["label"]
        payload = (root / f"{label}.json").read_bytes()
        lock = json.loads(payload)
        weights = json.loads(row["weights_pct"])
        verify(hashlib.sha256(payload).hexdigest() == row["locked_sha256"], f"{label}: compact lock changed")
        verify(lock["folds"] == folds[label]["validation_folds"] and lock["input_history"] == "full_record",
               f"{label}: compact split or history differs")
        count = len(weights) + int(lock["calibration"] is not None)
        verify(1 <= count == int(row["model_count"]) <= lock["max_models"] == MODEL_LIMIT
               and sum(weights.values()) == 100 and all(w > 0 for w in weights.values()),
               f"{label}: invalid compact weights or model count")
        verify(lock["subsets"][0]["weights_pct"] == weights, f"{label}: compact weights differ")
        if lock["selection_target"] == "archived_teacher_oof":
            verify(lock["teacher_recipe"] == teachers[label]["recipe"]
                   and lock["teacher_weights_pct"] == teachers[label]["weights_pct"],
                   f"{label}: teacher recipe differs")


def check_presentations(final):
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    for name, expected in (("benchmark-table", table71_lines()), ("pi-ekan-table", pi_ekan_lines()),
                           ("ncm-liu-reference", ncm_liu_reference_lines()), ("ncm-regime-table", ncm_regime_lines())):
        block = readme.split(f"<!-- {name}:start -->", 1)[1].split(f"<!-- {name}:end -->", 1)[0]
        verify(block.strip().splitlines() == expected, f"README {name} table differs")
    verify(not re.search(r"прежн|предыдущ(?:ая|ей|ую|ие) (?:сводк|оценк)", readme, re.IGNORECASE),
           "README references a superseded ReCharge result")

    best = read_best_observed()
    for row, base in zip(best, final, strict=True):
        label = row["label"]
        verify(label == base["label"], "Unexpected best-observed cohort order")
        verify(1 <= row["model_count"] <= MODEL_LIMIT, f"{label}: README compact budget exceeded")
        verify(all(math.isfinite(row[m]) and row[m] > 0 for m in SCOPES), f"{label}: invalid README score")

    notebook = json.loads((REPO / "Notebooks" / "PIKAN_table_7_1.ipynb").read_text(encoding="utf-8"))
    snapshots = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for stmt in ast.parse("".join(cell["source"])).body:
            if isinstance(stmt, ast.Assign) and any(isinstance(var, ast.Name) and var.id == "best_snapshot"
                                                    for var in stmt.targets):
                snapshots.append(list(csv.DictReader(ast.literal_eval(stmt.value).strip().splitlines())))
    verify(snapshots == [[{key: str(value) for key, value in row.items()} for row in best]],
           "Notebook snapshot differs from the public comparison")

    references = 0
    for markdown in REPO.rglob("*.md"):
        if any(part.startswith(".") or part in ("artifacts", "build", "dist")
               for part in markdown.relative_to(REPO).parts):
            continue
        for target in re.findall(r"\]\(([^)\s]+)\)", markdown.read_text(encoding="utf-8")):
            if target.startswith(("https://", "http://", "mailto:", "#")):
                continue
            path = target.split("#", 1)[0]
            verify((markdown.parent / path).exists(), f"{markdown.relative_to(REPO)}: missing {path}")
            references += 1
    for word in (ROOT / "neural_benchmark").glob("*.docx"):
        with ZipFile(word) as document:
            verify(document.testzip() is None and "word/document.xml" in document.namelist(), f"Broken DOCX: {word.name}")
    return references


def main():
    final = read_final()
    dev, test = check_comparison(final)
    check_liu_compact()
    check_ncm()
    links = check_presentations(final)
    print(f"Checked {len(final)} cohorts, {dev} development and {test} test batteries, {links} local Markdown links.")
    print("Liu and NCM scores, README tables and the notebook snapshot match their published sources.")


if __name__ == "__main__":
    main()
