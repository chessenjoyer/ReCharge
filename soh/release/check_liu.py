"""Check Liu's test cohorts, reference scores and compact ensembles."""

import gzip
import hashlib
import json
import math

from soh.release.check_common import EPSILON, MODEL_LIMIT, ROOT, SCOPES, equal, read_rows, verify


def check_charge_alignment():
    mapping = ROOT / "neural_benchmark/b1_charge_curves"
    expected = json.loads((mapping / "selection.json").read_bytes())["alignment_sha256"]
    with gzip.open(mapping / "charge_alignment.csv.gz", "rb") as source:
        verify(hashlib.file_digest(source, "sha256").hexdigest() == expected, "B1 cycle mapping differs from the lock")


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
