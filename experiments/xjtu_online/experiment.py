"""Evaluate a causal smoother and a mode-free blend on the published XJTU splits."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.xjtu_capacity.evaluate import load_variants
from experiments.xjtu_capacity.heldout import RESULTS, locked_recipe
from experiments.xjtu_pooled.add_to_release import combined_forecasts
from experiments.xjtu_pooled.protocol import GROUPS, KEY
from experiments.xjtu_pooled_physics.blend import (
    OUT, PREVIOUS, SEEDS, best_weights, load_predictions, predict, validation_digest,
)
from soh.metrics import pooled_scores, summarize

MEMBERS = ("ridge", "catboost", "histgb", "mlp", "tabpfn")
# First candidate is the identity. The second EMA supplies a lag correction.
FILTERS = [(1, 0)] + [(span, lag) for span in (3, 5, 9, 15, 25, 40, 64) for lag in (0, 0.5, 1)]
METRICS = ["rmse_pp", "mape_pct"]


def smooth(series, span, lag):
    """Use only the current estimate and earlier observations from this cell."""
    if not series.index.is_monotonic_increasing or series.index.has_duplicates:
        raise ValueError("Cycles must be strictly ordered within each cell")
    if span == 1:
        return series

    def ema(x):
        return x.groupby(level=["group", "cell"], sort=False).transform(
            lambda part: part.ewm(span=span, adjust=False).mean()
        )

    level = ema(series)
    return level + lag * (level - ema(level))


def _check_roster(frame, split):
    roster = json.loads((PREVIOUS / "plan.json").read_bytes())["batteries"]
    for group in GROUPS:
        expected = roster[group]
        if set(expected["development"]) & set(expected["test"]):
            raise ValueError("Development and test overlap")
        section = frame.xs(group, level="group")
        if set(section.index.get_level_values("cell")) != set(expected[split]):
            raise ValueError(f"{group}: invalid cell IDs")
        if split == "development":
            folds = section.index.get_level_values("cell").map(expected[split])
            np.testing.assert_array_equal(section.fold, folds)
    size = 17559 if split == "development" else 5587
    if len(frame) != size or set(frame.index.get_level_values("group")) != set(GROUPS):
        raise ValueError("Incomplete XJTU sample")
    if not np.isfinite(frame.to_numpy()).all() or (frame.target <= 0).any():
        raise ValueError("Invalid input")


def _controls(validation):
    frame = combined_forecasts(PREVIOUS, validation, include_blind=True)
    _check_roster(frame, "development" if validation else "test")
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
    seeds = cells.groupby(["group", "model", "seed"])[METRICS].mean()
    by_group = seeds.groupby(["group", "model"]).median().unstack()
    baseline = pd.read_csv(RESULTS / "heldout_comparison.csv", index_col="group")
    by_group.columns = [f"{model}_{metric}" for metric, model in by_group.columns]
    by_group = by_group.loc[list(GROUPS)]
    for metric in METRICS:
        np.testing.assert_allclose(by_group["published_" + metric], baseline["selected_" + metric],
                                   rtol=0, atol=1e-10)
    cells.to_csv(output / "test_cells.csv", index=False)
    paired_changes(cells).to_csv(output / "paired_changes.csv", index=False)
    by_group.loc["macro"] = by_group.mean()
    by_group.to_csv(output / "comparison.csv")
    print(by_group.loc["macro"].round(6).to_string())


def paired_changes(cells, draws=10000, seed=42):
    """Resample whole cells within each regime and retain the five paired runs."""
    rng = np.random.default_rng(seed)
    pair = cells[cells.model.isin(["blind", "blind_filtered"])]
    pair = pair.set_index(["group", "cell", "seed", "model"], verify_integrity=True)
    changes = []
    for group in GROUPS:
        data = pair.xs(group, level="group")
        names = data.index.unique("cell")
        order = pd.MultiIndex.from_product([names, SEEDS, ["blind", "blind_filtered"]])
        values = data.loc[order, METRICS].to_numpy().reshape(len(names), len(SEEDS), 2, 2)
        if len(data) != len(order) or not np.isfinite(values).all():
            raise ValueError(f"{group}: invalid cell pairs")
        ids = rng.integers(len(names), size=(draws, len(names)))
        # Row zero is the observed estimate using every battery exactly once.
        ids = np.vstack([np.arange(len(names)), ids])
        medians = np.median(values[ids].mean(axis=1), axis=1)
        changes.append(medians[:, 1] - medians[:, 0])
    delta = np.mean(changes, axis=0)
    lower, upper = np.quantile(delta[1:], [0.025, 0.975], axis=0)
    return pd.DataFrame(dict(metric=METRICS, delta=delta[0], lower=lower, upper=upper))
