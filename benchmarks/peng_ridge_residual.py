"""Test an additive boosting correction to Ridge on five strict-online Peng groups."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from soh.architecture_search import summarize
from soh.peng_challengers import FOLLOWUP_GROUPS
from soh.peng_data import build_features, source_bounds, targets
from soh.peng_run_data import load_groups

MODELS = ["base_ridge", "boost", "correction"]


def forecasts(train, query, api, seed, context, nominal, models):
    y = targets(train, nominal)
    idx, _ = api.subsample(np.arange(len(y)), y, api.context_cap, seed)
    if hashlib.sha256(np.asarray(idx, dtype="<i8").tobytes()).hexdigest() != context["sample_sha256"]:
        raise ValueError("Different training context")
    bounds = source_bounds(train)
    x, q = [build_features(c, *bounds, ["history"], api, age_last=False)["history"] for c in (train, query)]
    x, y = x[idx], y[idx]
    ridge = Ridge(alpha=1).fit(x, y)
    def boost(target):
        return HistGradientBoostingRegressor(random_state=seed).fit(x, target).predict(q)
    return dict(base_ridge=ridge.predict(q), boost=boost(y), correction=boost(y - ridge.predict(x)))


def run(root, out):
    out.mkdir(parents=True, exist_ok=True)
    groups = list(load_groups(root, FOLLOWUP_GROUPS))
    plans, validation, test = {}, [], []
    for group in groups:
        frame = group.validation_frame(MODELS, forecasts)
        ids = frame.index.get_level_values("cell").to_numpy()
        losses = []
        for weight in np.arange(101) / 100:
            pred = frame.base_ridge + weight * frame.correction
            metrics, _ = summarize(ids, frame.target.to_numpy(), pred.to_numpy())
            losses.append(metrics["macro_rmse_pp"])
            validation.append(dict(group=group.name, weight=weight, **metrics))
        plans[group.name] = int(np.argmin(losses)) / 100
    lock = out / "weights.json"
    if lock.exists() and json.loads(lock.read_bytes()) != plans:
        raise ValueError("Existing validation weights differ")
    lock.write_text(json.dumps(plans, indent=2), encoding="utf8")
    pd.DataFrame(validation).to_csv(out / "validation.csv", index=False)
    for group in groups:
        for seed, frame, incumbent in group.test_frames(MODELS, forecasts):
            ids = frame.index.get_level_values("cell").to_numpy()
            corrected = frame.base_ridge + plans[group.name] * frame.correction
            for name, pred in (("ridge", frame.base_ridge), ("boost", frame.boost),
                               ("corrected", corrected), ("main", incumbent)):
                metrics, _ = summarize(ids, frame.target.to_numpy(), pred.to_numpy())
                test.append(dict(group=group.name, seed=seed, model=name, **metrics))
    data = pd.DataFrame(test)
    data.to_csv(out / "test_by_seed.csv", index=False)
    data.groupby(["group","model"])[["macro_rmse_pp","macro_mape_pct"]].median().to_csv(out / "summary.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    with threadpool_limits(limits=2):
        run(args.artifacts, args.output)
