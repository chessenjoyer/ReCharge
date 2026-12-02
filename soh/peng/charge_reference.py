"""Replay the released Peng ensemble alongside its constituent forecasts."""
import json

import numpy as np
import pandas as pd

from soh.blend_selection import mix
from soh.constants import PROCESSED_RESULTS
from soh.peng import additive_gp, bias, damage_filter
from soh.peng.data import read_cells, source_folds
from soh.peng.ensemble import component_count, layout, trend
from soh.peng.history import lag_corrected_level
from soh.peng.run_data import row_index


AGE_MODEL = "age_reference"


def components(plan):
    """Base predictor weights of a release plan, before calibration or filtering."""
    if plan["selected"] == additive_gp.NAME:
        return plan[additive_gp.NAME]["weights"]
    return plan["base"]["weights"]


def postprocess(values, frame, config):
    """Apply Holt, lag correction, then the damage filter using each cell's observed prefix."""
    rows, segments = layout(frame)
    forecast = trend(np.asarray(values), rows, segments, config.get("holt_span", 1))
    if config.get("lag_correction"):
        forecast = lag_corrected_level(forecast, rows, segments, **config["lag_correction"])
    return damage_filter.apply(forecast, rows, segments, config.get("damage_filter"))


def _causal_filters(plan):
    config = {"holt_span": plan["base"]["span"]}
    if plan["selected"] == "temporal":
        config["lag_correction"] = {k: plan["temporal"][k] for k in ("span", "downward_only")}
    return config


def _calibration(group, plan, predictors, splits):
    pieces = []
    for source, query, seed, manifest in splits:
        idx = row_index(query)
        pieces.append(bias.proposals(source, query, group, seed, manifest, predictors.loc[idx], plan["base"]))
    return pd.concat(pieces, verify_integrity=True).loc[predictors.index]


def reference(group, plan, frame, splits, *, calibration=None):
    """Replay the pre-damage-filter estimate without passing a query target to the estimator."""
    predictors = frame.drop(columns="target")
    if plan["selected"] == "bias":
        if calibration is None:
            calibration = _calibration(group, plan, predictors, splits)
        # proposals() applies the archived Holt span before constructing its corrections.
        return bias.predict(calibration, plan["bias"]).to_numpy()
    return postprocess(mix(predictors, components(plan)), predictors, _causal_filters(plan))


class CurrentEnsemble:
    """Return each group's individual model columns, exact final forecast and recipe."""

    def __init__(self):
        self.anchors = json.loads((PROCESSED_RESULTS / "peng_physics_final/plans.json").read_bytes())
        self.filters = json.loads((PROCESSED_RESULTS / "peng_damage_filter/plans.json").read_bytes())

    def _replay(self, group, frame, splits):
        plan = self.anchors[group.name]
        weights = dict(components(plan))
        frame = frame.loc[:, ["target", *weights]].copy()
        processing = _causal_filters(plan)
        calibration = None
        if plan["selected"] == "bias":
            correction = plan["bias"]
            if correction["method"] != "age" or processing["holt_span"] != 1:
                raise ValueError(f"Unknown published age calibration in {group.name}")
            calibration = _calibration(group, plan, frame.drop(columns="target"), splits)
            # The median training-cell SoH curve is a fitted predictor in its own right.
            frame[AGE_MODEL] = calibration.base + calibration.age
            weight = correction["weight"]
            weights = {name: (1 - weight) * value for name, value in weights.items()}
            weights[AGE_MODEL] = weight
        pred = reference(group, plan, frame, splits, calibration=calibration)
        params = self.filters[group.name]["params"]
        if params:
            processing["damage_filter"] = params
            pred = postprocess(pred, frame, {"damage_filter": params})
        if not np.isfinite(pred).all():
            raise ValueError(f"Incomplete ensemble forecasts in {group.name}")
        recipe = {"weights": weights, "model_count": component_count(weights), "postprocessing": processing}
        return frame, pred, recipe

    def validation(self, group):
        weights = components(self.anchors[group.name])
        frame = group.validation_frame(weights, additive_gp.predictions)
        splits = [(src, valid, 0, ctx) for (src, valid), ctx in
                  zip(source_folds(group.train), group.folds, strict=True)]
        return self._replay(group, frame, splits)

    def test(self, group):
        heldout = read_cells(group.test_paths, group.roster, group.api)
        contexts = json.loads((group.reference / "contexts.json").read_bytes())
        for seed, frame, _ in group.test_frames(components(self.anchors[group.name]), additive_gp.predictions):
            frame, pred, _ = self._replay(group, frame, [(group.train, heldout, seed, contexts[str(seed)])])
            yield seed, frame, pred
