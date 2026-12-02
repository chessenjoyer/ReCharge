"""Fit Peng ensemble weights on validation batteries, then score the frozen plans."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.blend_selection import mix
from soh.constants import MAX_ENSEMBLE_MODELS, PROCESSED_RESULTS
from soh.metrics import summarize
from soh.peng.charge_blend import select_weights
from soh.peng.charge_reference import CurrentEnsemble, postprocess
from soh.peng.data import author_api
from soh.peng.ensemble import component_count
from soh.peng.evaluation import paired_risk
from soh.peng.history import KEY, align
from soh.peng.protocol import locked
from soh.peng.run_data import load_groups


CNN = ("cnn_transformer", "cnn_cbam_transformer")
METRICS = ["rmse_pp", "mape_pct"]


def add_cnn(frame, paths, expected_cells):
    """Match saved forecasts by battery and original CSV row, checking each split."""
    parts = []
    for path, batteries in zip(paths, expected_cells, strict=True):
        with np.load(path, allow_pickle=False) as archive:
            part = pd.DataFrame({k: archive[k] for k in [*KEY, "target", *CNN]})
        if set(part.cell) != set(batteries):
            raise ValueError(f"Different battery roster in {path}")
        parts.append(part)
    heads = align(pd.concat(parts), frame.index, frame.target.to_numpy())
    return frame.join(heads[list(CNN)], validate="one_to_one")


def choose(frame, incumbent, current_recipe):
    """Compare the original ensemble, refitted base models, and refits with CNNs on validation."""
    cells = frame.index.get_level_values("cell").to_numpy()
    truth = frame.target.to_numpy()

    def errors(pred):
        return summarize(cells, truth, pred)[1][METRICS].to_numpy()

    baseline = errors(incumbent)
    original = dict(kind="incumbent", **current_recipe)
    rows = []
    options = []

    def record(pool, recipe, per_cell):
        risk = paired_risk(per_cell, baseline)
        allowed = recipe["model_count"] <= MAX_ENSEMBLE_MODELS
        rows.append(dict(pool=pool, allowed=allowed, models=recipe["model_count"],
                         rmse_pp=per_cell[:, 0].mean(), mape_pct=per_cell[:, 1].mean(), risk=risk,
                         weights=json.dumps(recipe["weights"], sort_keys=True),
                         postprocessing=json.dumps(recipe["postprocessing"], sort_keys=True)))
        if allowed:
            options.append((risk, pool, recipe))

    record("current", original, baseline)
    old_processing = current_recipe["postprocessing"]
    # Holt is linear. Applying it to each head lets us fit weights for the smoothed mix.
    for span in sorted({1, old_processing["holt_span"]}):
        holt = {"holt_span": span}
        features = frame.copy()
        if span != 1:
            for name in features.columns.drop("target"):
                features[name] = postprocess(frame[name].to_numpy(), frame, holt)
        filters = [holt]
        if span == old_processing["holt_span"] and old_processing != holt:
            filters.append(old_processing)
        for pool in ("legacy", "legacy_and_cnn"):
            candidates = features.drop(columns=list(CNN)) if pool == "legacy" else features
            weights = select_weights(candidates)
            for processing in filters:
                recipe = dict(kind="blend", weights=weights, model_count=component_count(weights),
                              postprocessing=processing)
                prediction = postprocess(mix(frame, weights), frame, processing)
                record(pool, recipe, errors(prediction))
    # Keep the original on ties. The legacy-only search isolates the effect of refitting weights.
    legacy_options = [option for option in options if option[1] != "legacy_and_cnn"]
    _, _, best = min(options, key=lambda option: option[0])
    _, _, control = min(legacy_options, key=lambda option: option[0])
    return {"selected": best, "without_cnn": control}, rows


def select_all(artifacts, forecasts, out, baseline):
    plans, audit = {}, []
    for group in load_groups(artifacts):
        frame, old, recipe = baseline.validation(group)
        paths = [forecasts / group.name / f"fold_{k}.npz" for k in range(len(group.folds))]
        frame = add_cnn(frame, paths, [f["valid"] for f in group.folds])
        plans[group.name], candidates = choose(frame, old, recipe)
        audit.extend(dict(group=group.name, **c) for c in candidates)
        print(f"Validation complete: {group.name}", flush=True)
    if len(plans) != 11:
        raise ValueError("Expected 11 validation groups")
    locked(out/"plans.json", plans)
    pd.DataFrame(audit).to_csv(out/"validation.csv", index=False)


def score_all(artifacts, forecasts, out, baseline):
    plans = json.loads((out/"plans.json").read_bytes())
    previous = pd.read_csv(PROCESSED_RESULTS/"peng_damage_filter/by_seed.csv").query("method == 'selected'")
    previous = previous.set_index(["group", "seed"], verify_integrity=True)
    cells = []
    for group in load_groups(artifacts):
        for seed, frame, old in baseline.test(group):
            path = forecasts / group.name / f"test_{seed}.npz"
            frame = add_cnn(frame, [path], [group.roster["per_cell"]])
            predictions = {"current": old}
            for method, plan in plans[group.name].items():
                if component_count(plan["weights"]) != plan["model_count"] or plan["model_count"] > MAX_ENSEMBLE_MODELS:
                    raise ValueError(f"Invalid model budget in {group.name}")
                predictions[method] = (old if plan["kind"] == "incumbent" else
                                       postprocess(mix(frame, plan["weights"]), frame, plan["postprocessing"]))
            for method, p in predictions.items():
                scores, detail = summarize(frame.index.get_level_values("cell").to_numpy(), frame.target.to_numpy(), p)
                if method == "current":
                    columns = ["scored_rows","macro_rmse_pp","macro_mape_pct"]
                    np.testing.assert_allclose([scores[c] for c in columns],
                                               previous.loc[(group.name, seed), columns].to_numpy(dtype=float),
                                               rtol=0, atol=2e-6)
                cells.append(detail.assign(group=group.name, seed=seed, method=method))
        print(f"Test complete: {group.name}", flush=True)
    per_cell = pd.concat(cells, ignore_index=True)
    per_seed = per_cell.groupby(["group","seed","method"])[METRICS].mean()
    if len(per_seed) != 11 * 5 * 3:
        raise ValueError("Missing or repeated test group, seed or method")
    per_cell.to_csv(out/"by_cell.csv", index=False)
    per_seed.to_csv(out/"by_seed.csv")
    scores = per_seed.groupby(["group","method"]).median().unstack("method")
    scores.columns = [f"{method}_{metric}" for metric, method in scores.columns]
    paper = pd.read_csv(PROCESSED_RESULTS/"full_suite/peng_article_refit.csv").set_index("unit")
    paper = paper[["paper_model","refit_rmse_pp","refit_mape_pct"]].rename(
        columns={"refit_rmse_pp":"peng_rmse_pp","refit_mape_pct":"peng_mape_pct"})
    paper.join(scores, validate="one_to_one").rename_axis("group").to_csv(out/"by_group.csv")


def train_cnn(artifacts, forecasts, output, device, stage):
    subprocess.run([
        sys.executable, "-m", "benchmarks.peng_charge_articles", "--attention-only", "--all-groups",
        "--sources", str(artifacts / "article_sources"), "--reference", str(artifacts / "soh_peng_full_20261201"),
        "--output", str(output / "cnn_metrics"), "--predictions", str(forecasts), "--device", device,
        "--stage", stage,
    ], check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True, help="ReCharge data and base predictions.")
    parser.add_argument("--output", type=Path, help="Results directory (default: ARTIFACTS/peng_cnn_blend).")
    parser.add_argument("--forecasts", type=Path, help="Per-cycle CNN forecasts (default: OUTPUT/curves).")
    parser.add_argument("--train-cnn", action="store_true",
                        help="Train both CNNs for each stage; test runs after validation weights are saved.")
    parser.add_argument("--device", choices=("auto","cuda","cpu"), default="auto",
                        help="Device for CNN training (default: CUDA if available, otherwise CPU).")
    parser.add_argument("--stage", choices=("all","select","score"), default="all")
    args = parser.parse_args(argv)
    artifacts = args.artifacts.resolve()
    output = args.output or artifacts / "peng_cnn_blend"
    forecasts = args.forecasts or output / "curves"
    output.mkdir(parents=True, exist_ok=True)
    current = CurrentEnsemble()
    with threadpool_limits(limits=2):
        if args.stage in ("select","all"):
            if args.train_cnn:
                train_cnn(artifacts, forecasts, output, args.device, "validation")
            select_all(artifacts, forecasts, output, current)
        if args.stage in ("score","all"):
            if args.train_cnn:
                plans = json.loads((output/"plans.json").read_bytes())
                api = author_api(artifacts/"article_sources/peng_srl_soh")
                complete = all(set(plans.get(name, {})) == {"selected", "without_cnn"}
                               for name, _, _ in api.data.FIT_UNITS)
                if not complete or len(plans) != len(api.data.FIT_UNITS):
                    raise ValueError("Select ensemble weights for every Peng group before the test stage")
                train_cnn(artifacts, forecasts, output, args.device, "test")
            score_all(artifacts, forecasts, output, current)


if __name__ == "__main__":
    main()
