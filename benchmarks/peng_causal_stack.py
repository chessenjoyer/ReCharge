"""Battery-paired validation of bounded blend updates and causal trend filtering."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from threadpoolctl import threadpool_limits

from benchmarks.peng_liu_models import locked
from soh.blend_selection import mix
from soh.metrics import summarize
from soh.peng.challengers import new_predictions
from soh.peng.data import read_cells, source_folds
from soh.peng.history import KEY, segments_for
from soh.peng.liu_models import NAMES
from soh.peng.run_data import load_groups, row_index
from soh.peng import trajectory


EXTRA = ("gbdt_raw", "gbdt_history", "gbdt_srl", "tabpfn_raw", "tabpfn_history")
SHARES = (.025, .05, .10, .20, .35, .50, 1.)
SPANS = (1, 3, 8, 20, 48)


def trend(values, rows, segments, span):
    """Damped Holt level estimate; reset after a missing cycle or battery change."""
    if span == 1:
        return values
    alpha, damping = 2. / (1 + span), .9
    beta = alpha * alpha / 2
    # forecast = level + damping*slope; update both states from its innovation.
    a1 = 1 - alpha + damping * (1 - beta)
    a2 = damping * (1 - alpha)
    result = np.empty_like(values, dtype=float)
    for seg in segments:
        cuts = np.r_[0, 1 + np.flatnonzero(np.diff(rows[seg]) != 1), seg.stop-seg.start]
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            part = slice(seg.start+lo, seg.start+hi)
            x = values[part]
            result[part] = x[0] + lfilter([alpha, damping*(beta-alpha)], [1., -a1, a2], x-x[0])
    return result


def update_weights(original, name, share):
    if share == 1:
        return {name: 1.}
    weights = dict(original)
    weights.setdefault(name, 0.)
    while sum(2 if k.startswith("tabm_") or k == "trajectory_radial" else 1 for k in weights) > 5:
        del weights[min((k for k in weights if k != name), key=weights.get)]
    total = sum(weights.values())
    weights = {k: (1-share)*v/total for k, v in weights.items()}
    weights[name] += share
    return weights


def load_cache(folder, cells, models):
    idx = row_index(cells)
    manifest = json.loads((folder/"context.json").read_bytes())
    if manifest["query"] != [c.cell_id for c in cells] or manifest["query_rows"] != len(idx):
        raise ValueError(f"Battery roster mismatch: {folder}")
    return pd.DataFrame({k: np.load(folder/(k+".npy"), allow_pickle=False) for k in models}, index=idx)


def layout(frame):
    ids, rows = [frame.index.get_level_values(k).to_numpy() for k in KEY]
    return rows, segments_for(ids, rows)


def choose(frame, incumbent, extra):
    y = frame.target.to_numpy()
    rows, seg = layout(frame)
    starts = [s.start for s in seg]
    lengths = np.array([s.stop-s.start for s in seg])

    def losses(pred):
        err = pred-y
        rmse = np.sqrt(np.add.reduceat(err**2, starts)/lengths)
        mape = np.add.reduceat(np.abs(err)/y, starts)/lengths
        return np.column_stack((rmse, mape))

    base = losses(mix(frame, incumbent))
    def risk(pred):
        delta = (losses(pred)-base)/base.mean(axis=0)
        upper = delta.mean(axis=0) + delta.std(axis=0, ddof=1)/np.sqrt(len(seg))
        return float(upper.max())

    def plan(w, span, score):
        return dict(weights=w, span=span, paired_risk=score)

    raw = plan(incumbent, 1, 0.)
    blended = raw
    for name in (*NAMES, *extra):
        for share in SHARES:
            weights = update_weights(incumbent, name, share)
            value = risk(mix(frame, weights))
            if value < blended["paired_risk"] - 1e-10:
                blended = plan(weights, 1, value)

    def smooth(start):
        best = start
        pred = mix(frame, start["weights"])
        for span in SPANS[1:]:
            value = risk(trend(pred, rows, seg, span))
            if value < best["paired_risk"] - 1e-10:
                best = plan(start["weights"], span, value)
        return best

    filtered, combined = smooth(raw), smooth(blended)
    primary = min((raw, filtered, blended, combined), key=lambda p: p["paired_risk"])
    return dict(current=raw, blend=blended, filter=filtered, primary=primary)


def predict_components(source, query, api, seed, context, nominal, names):
    args = source, query, api, seed, context, nominal, names
    return {**new_predictions(*args), **trajectory.predictions(*args)}


def run(root, out, include_trajectory):
    cache = root/"liu_peng_online_200epochs_es20"
    out.mkdir(parents=True, exist_ok=True)
    plans = {}
    extra = (*EXTRA, *trajectory.TRAJECTORY) if include_trajectory else EXTRA
    locked(out/"protocol.json", dict(extra=extra, shares=SHARES, spans=SPANS, seeds=list(range(5)),
           primary="minimum worst paired one-standard-error bound on relative RMSE and MAPE"))
    for g in load_groups(root):
        old = g.original["weights"]
        frame = g.validation_frame(set(old) | set(extra), predict_components)
        forecasts = pd.concat([load_cache(cache/g.name/f"fold{i}", valid, NAMES)
                               for i, (_, valid) in enumerate(source_folds(g.train))], verify_integrity=True)
        frame = frame.join(forecasts, validate="one_to_one")
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError("Missing OOF predictions")
        plans[g.name] = choose(frame, old, extra)
        print("Validation", g.name, plans[g.name]["primary"], flush=True)
    if len(plans) != 11:
        raise ValueError("Incomplete validation")
    locked(out/"weights.json", plans)
    records = []
    for g in load_groups(root):
        arms = plans[g.name]
        needed = set().union(*(p["weights"] for p in arms.values()))
        liu = sorted(needed.intersection(NAMES))
        cells = read_cells(g.test_paths, g.roster, g.api)
        for seed, frame, baseline in g.test_frames(needed.difference(liu), predict_components):
            frame = frame.join(load_cache(cache/g.name/f"seed{seed}", cells, liu), validate="one_to_one")
            rows, seg = layout(frame)
            np.testing.assert_allclose(mix(frame, arms["current"]["weights"]), baseline, atol=3e-7, rtol=0)
            for arm,p in arms.items():
                pred = trend(mix(frame, p["weights"]), rows, seg, p["span"])
                m, _ = summarize(frame.index.get_level_values("cell").to_numpy(), frame.target.to_numpy(), pred)
                records.append(dict(group=g.name, seed=seed, arm=arm, **m))
        print("Test", g.name, flush=True)
    scores = pd.DataFrame(records)
    scores.to_csv(out/"by_seed.csv", index=False)
    table = scores.groupby(["group","arm"])[["macro_rmse_pp","macro_mape_pct"]].median()
    table.to_csv(out/"by_group.csv")
    print(table.groupby("arm").mean().to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("artifacts", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--trajectory", action="store_true", help="Include multiscale ridge and its radial correction.")
    args = parser.parse_args()
    with threadpool_limits(2):
        run(args.artifacts.resolve(), args.output, args.trajectory)
