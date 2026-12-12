"""Evaluate a causal smoother and a mode-free blend on the published XJTU splits."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.xjtu_capacity.evaluate import load_variants
from experiments.xjtu_capacity.heldout import RESULTS, locked_recipe
from experiments.xjtu_pooled.add_to_release import combined_forecasts
from experiments.xjtu_pooled.protocol import KEY, check_roster
from experiments.xjtu_pooled_physics.blend import (
    OUT, PREVIOUS, SEEDS, best_weights, load_predictions, predict, validation_digest,
)
from soh.metrics import pooled_scores, summarize
from soh.xjtu.evaluation import METRICS, paired_changes, regime_scores, smooth

MEMBERS = ("ridge", "catboost", "histgb", "mlp", "tabpfn")
# First candidate is the identity. The second EMA supplies a lag correction.
FILTERS = [(1, 0)] + [(span, lag) for span in (3, 5, 9, 15, 25, 40, 64) for lag in (0, 0.5, 1)]


def _controls(validation):
    frame = combined_forecasts(PREVIOUS, validation, include_blind=True)
    check_roster(frame, "development" if validation else "test")
    return frame


def _validation():
    frame = _controls(True)
    base = load_predictions(OUT, "validation")
    pd.testing.assert_index_equal(frame.index, base.index)
    variants = load_variants(RESULTS, base)
    recipe = locked_recipe()
    frame["published"] = 0.
    for model, weight in recipe["weights"].items():
        variant = recipe["variants"][model]
        component = base[model] if variant == "baseline" else variants[f"{model}__{variant}"]
        frame["published"] += weight * component
    return frame


def _objective(frame, prediction):
    # Reproduce the original pooled-per-regime validation objective.
    scores = [pooled_scores(group.target, prediction.loc[group.index])
              for _, group in frame.groupby(level="group")]
    return np.mean(scores, axis=0)


def choose_filter(frame, source):
    reference = _objective(frame, source)
    trials = []
    for span, lag in FILTERS:
        errors = _objective(frame, smooth(source, span, lag))
        trials.append(dict(span=span, lag=lag, rmse_pp=errors[0], mape_pct=errors[1],
                           cost=max(errors / reference)))
    best = min(trials, key=lambda row: row["cost"])
    return {"span": best["span"], "lag": best["lag"]}, pd.DataFrame(trials)


def _blend(frame, weights, mode, suffix=""):
    names = {f"pooled_{mode}__{name}": w for name, w in weights.items()}
    return pd.Series(predict(frame, names, suffix), index=frame.index)


def selection():
    frame = _validation()
    expected = locked_recipe()["selected"]
    np.testing.assert_allclose(_objective(frame, frame.published), [expected[m] for m in METRICS], atol=1e-10, rtol=0)
    raw = frame.filter(regex="^pooled_blind__").rename(columns=lambda c: c.removeprefix("pooled_blind__"))
    raw["target"] = frame.target
    reference = np.array(pooled_scores(raw.target, raw.tabpfn)) / 100
    weights = best_weights(raw, MEMBERS, reference)
    blind = _blend(frame, weights, "blind")
    plan = {"validation_sha256": validation_digest(frame), "blind_weights": weights}
    trials = {}
    for label, series in (("published", frame.published), ("blind", blind)):
        plan[label], trials[label] = choose_filter(frame, series)
    return plan, pd.concat(trials, names=["model", "trial"])


def select(output):
    plan, grid = selection()
    output.mkdir(exist_ok=True, parents=True)
    (output / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    grid.to_csv(output / "validation.csv")
    print(json.dumps(plan, indent=2))


def score(output):
    plan = json.loads((output / "plan.json").read_bytes())
    # Rebuild the lock from validation inputs before opening any test files.
    if plan != selection()[0]:
        raise ValueError("Recipe differs from the validation-only selection")
    frame = _controls(False)
    release = pd.read_csv(RESULTS / "heldout_predictions.csv.gz").set_index(KEY, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(frame.index, release.index)
    np.testing.assert_allclose(frame.target, release.target, atol=1e-9, rtol=0)
    rows = []
    for seed in SEEDS:
        suffix = f"__s{seed}"
        published = release["selected" + suffix]
        blind = _blend(frame, plan["blind_weights"], "blind", suffix)
        forecasts = {
            "published": published,
            "filtered": smooth(published, **plan["published"]),
            "blind": blind,
            "blind_filtered": smooth(blind, **plan["blind"]),
            "matched_tagged": _blend(frame, plan["blind_weights"], "tagged", suffix),
            "blind_tabpfn": frame["pooled_blind__tabpfn" + suffix],
        }
        for group, part in frame.groupby(level="group"):
            ids = part.index.get_level_values("cell")
            for name, estimates in forecasts.items():
                _, cells = summarize(ids, part.target, estimates.loc[part.index])
                rows.append(cells.assign(model=name, group=group, seed=seed))
    cells = pd.concat(rows, ignore_index=True)
    by_group = regime_scores(cells, include_peng=False)
    baseline = pd.read_csv(RESULTS / "heldout_comparison.csv", index_col="group")
    for metric in METRICS:
        np.testing.assert_allclose(by_group.loc[baseline.index, "published_" + metric], baseline["selected_" + metric],
                                   rtol=0, atol=1e-10)
    cells.to_csv(output / "test_cells.csv", index=False)
    paired_changes(cells).to_csv(output / "paired_changes.csv", index=False)
    by_group.to_csv(output / "comparison.csv")
    print(by_group.loc["macro"].round(6).to_string())
