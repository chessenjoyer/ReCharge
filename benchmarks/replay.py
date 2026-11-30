"""Replay the published Liu and Yohannes comparisons from pinned local artifacts."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from .summary import read_best_observed


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "processed_results"
# The training scripts are also executable directly from their research directory.
sys.path.insert(0, str(ROOT / "experiments" / "soh"))

import pikan_full_history as history
import pikan_table71 as liu
import xjtu_ncm_regimes as ncm
import xjtu_physics_matched as neural
import xjtu_piekan_article_audit as yohannes_audit
import xjtu_piekan_matched_benchmark as yohannes
from pikan_author_honest_blends import offline_charge, predict_extra, smooth
from pikan_causal_blend_search import scoreable
from pikan_full_history_profiles import fit as fit_profiles
from pikan_wide_blends import predict_added


YOHANNES_COMMIT = "40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa"
LIU_BANKS = {
    "XJTU_B1": "xjtu_transfer_physics/b1_robust_loss",
    "XJTU_B3": "full_history_compact_shards/a/XJTU_B3",
    "XJTU_B6": "xjtu_transfer_physics/retrospective/XJTU_B6",
    "TJU_B2": "full_history_profiles/TJU_B2",
    "TJU_B3": "full_history_profiles/TJU_B3",
    "MIT": "full_history_compact_shards/e/MIT",
    "HUST": "full_history_profiles/HUST",
}
REFIT_GROUPS = {"XJTU_B3", "TJU_B2", "TJU_B3", "MIT", "HUST"}
TARGET_KEY = ["cell", "cycle"]
METRICS = ["rmse", "mape"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_commit(repository, expected):
    actual = subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()
    if actual != expected:
        raise ValueError(f"Expected {expected} at {repository}, got {actual}")
    if subprocess.run(["git", "-C", str(repository), "diff", "--quiet", "HEAD", "--"]).returncode:
        raise ValueError(f"Tracked files differ from {expected} at {repository}")


def bind_inputs(workspace):
    artifacts = workspace / "artifacts"
    liu.ART = artifacts
    liu.REPO = history.REPO = artifacts / "article_sources/upstream_pikan"
    history.TABLE = artifacts / "pikan_table71"
    yohannes.AUTHOR = artifacts / "article_sources/yohannes_pi_ekan"
    yohannes.CSV = yohannes.AUTHOR / "DataSet/XJTU (NCM)/PS-BO Window Selected"
    yohannes.ARCHIVE = yohannes.AUTHOR / "Results/SOH_estimation/IAW_PI_EKAN_SOH/NCM"
    yohannes_audit.AUTHOR, yohannes_audit.ARCHIVE = yohannes.AUTHOR, yohannes.ARCHIVE
    return artifacts


def prediction_bank(folder, recipe):
    scores = pd.read_csv(folder / "all_subset_metrics.csv").set_index("recipe", verify_integrity=True)
    archive_row = scores.loc[recipe]
    selection = folder / "selection.json"
    if sha256(selection) != archive_row.locked_sha256:
        raise ValueError(f"Frozen recipe hash differs in {folder}")
    lock = json.loads(selection.read_bytes())
    frozen = next(row for row in lock["subsets"] if row["recipe"] == recipe)
    weights = frozen["weights_pct"]
    if weights != json.loads(archive_row.weights_pct) or sum(weights.values()) != 100:
        raise ValueError(f"Frozen weights differ in {folder}")
    rows = pd.read_csv(folder / "test_rows_without_labels.csv")
    if not rows.columns.isin([*TARGET_KEY, "observable"]).all() or rows.duplicated(TARGET_KEY).any():
        raise ValueError(f"Unexpected test manifest in {folder}")
    path = folder / "base_predictions_without_labels.npz"
    with np.load(path, allow_pickle=False) as artifact:
        if "final_predictions" in artifact.files:
            names = artifact["recipe_names"].tolist()
            forecast = artifact["final_predictions"][:, names.index(recipe)]
        else:
            weights_vector = [weights.get(name, 0) / 100 for name in artifact["candidate_names"]]
            forecast = artifact["base"] @ weights_vector
    if len(forecast) != len(rows) or not np.isfinite(forecast).all():
        raise ValueError(f"Invalid forecasts in {folder}")
    return rows.assign(prediction=forecast), lock, weights, archive_row


def refit_liu(label, lock, weights):
    cohort = liu.COHORTS[history.NAMES.index(label)]
    dataset, batch, group, nominal = cohort
    development_paths, test_paths = liu.cell_files(dataset, batch, group)
    frame, x = history.read_profiles(development_paths, nominal)
    held, z = history.read_profiles(test_paths)
    if not set(frame.cell).isdisjoint(held.cell) or "target" in held:
        raise ValueError(f"Target or battery overlap in {label}")
    ids = np.flatnonzero(scoreable(frame))
    if label == "MIT":
        bank = {name: predict_added(name, frame, x["CatBoost_history"], ids, z["CatBoost_history"])
                for name in weights}
    elif label == "XJTU_B3":
        bank = {name: predict_extra(name, x["sensor_history"][ids], frame.target.to_numpy()[ids],
                                    z["sensor_history"], offline_charge(x["CatBoost_raw"])[ids],
                                    offline_charge(z["CatBoost_raw"])) for name in weights}
    else:
        bank = fit_profiles((frame, x), (held, z))
    estimate = sum(weight / 100 * smooth(held, bank[name], lock["filters"][name])
                   for name, weight in weights.items())
    return held.assign(prediction=estimate)


def metrics_on_liu(part, forecast):
    keyed = forecast.set_index(TARGET_KEY, verify_integrity=True).prediction
    aligned = keyed.loc[pd.MultiIndex.from_frame(part[TARGET_KEY])].to_numpy()
    score = liu.author_metric_audit(part.dataset.iat[0], part.target.to_numpy(np.float32), aligned)
    return aligned, [score[f"author_{name}"] for name in METRICS], score["author_excluded_rows"]


def run_liu(artifacts, compact_dir, output, refit):
    verify_commit(liu.REPO, liu.COMMIT)
    liu.OUT = output / "liu_author"
    liu.run(author_source=artifacts / "article_sources" / "pikan")
    rows = pd.read_csv(liu.OUT / "test_predictions.csv")
    if rows.duplicated(TARGET_KEY).any():
        raise ValueError("Duplicate Liu test battery and cycle")
    author = pd.read_csv(liu.OUT / "metrics.csv").query("method == 'published_checkpoint'")
    source_cells = pd.read_csv(liu.OUT / "cells.csv")
    workbook = pd.read_csv(liu.OUT / "published_workbook_check.csv")
    table71 = pd.read_csv(liu.OUT / "published_table71.csv")
    folds = json.loads((PROCESSED / "full_history/folds.json").read_bytes())
    records, predictions = [], []
    for index, published in enumerate(read_best_observed()):
        label = published["label"]
        dataset, batch, group, _ = liu.COHORTS[index]
        part = rows.loc[rows.dataset.eq(dataset) & rows.group.eq(group)].copy()
        test_cells = set(part.cell)
        split = folds[label]
        development = set(split["validation_folds"])
        upstream_development = source_cells.loc[
            source_cells.dataset.eq(dataset) & source_cells.group.eq(group) & source_cells.split.eq("train"), "source"
        ].str.removeprefix("Data/")
        if test_cells != set(split["test_cells"]) or not test_cells.isdisjoint(development):
            raise ValueError(f"Liu battery split differs in {label}")
        if set(upstream_development) != development:
            raise ValueError(f"Liu development batteries differ in {label}")
        if (len(test_cells), len(part)) != (published["test_cells"], published["matched_rows"]):
            raise ValueError(f"Unexpected test coverage in {label}")
        if published["run"] == "compact_five":
            folder = compact_dir / label
        else:
            folder = artifacts / "pikan_table71" / LIU_BANKS[label]
            if not folder.is_dir() and published["run"] == "full_history_compact":
                folder = artifacts / "pikan_table71/full_history_compact" / label
        past, lock, weights, archive = prediction_bank(folder, published["recipe"])
        recorded = lock["folds"] if "folds" in lock else lock["development_cells"]
        if set(recorded) != development or set(past.cell) != test_cells:
            raise ValueError(f"Archived split differs in {label}")
        old_prediction, scores, omitted = metrics_on_liu(part, past)
        np.testing.assert_allclose(scores, [published[m] for m in METRICS], atol=1e-9, rtol=0)
        baseline = author.loc[author.dataset.eq(dataset) & author.group.eq(group)].iloc[0]
        mode = "frozen_predictions"
        evaluated = old_prediction
        if refit and label in REFIT_GROUPS:
            evaluated, fitted_scores, _ = metrics_on_liu(part, refit_liu(label, lock, weights))
            np.testing.assert_allclose(fitted_scores, scores, atol=1e-6, rtol=0)
            np.testing.assert_allclose(evaluated, old_prediction, atol=1e-6, rtol=0)
            mode = "fixed_recipe_refit"
            scores = fitted_scores
        article = table71.loc[table71.dataset.eq(dataset) & table71.group.eq(group)]
        exact = workbook.loc[workbook.dataset.eq(dataset) & workbook.group.eq(group)]
        record = dict(label=label, test_batteries=len(test_cells), matched_cycles=len(part), scored_cycles=len(part)-omitted,
                      recipe=published["recipe"], model_count=published["model_count"], replay_mode=mode,
                      selection_sha256=archive.locked_sha256)
        for metric, score in zip(METRICS, scores, strict=True):
            table_min = article.loc[article.metric.eq(metric.upper()), "converted_value"].min()
            exact_min = 100 * exact.loc[exact.metric.eq(metric.upper()), "workbook_mean"].min()
            np.testing.assert_allclose(table_min, published[f"paper_{metric}"], atol=1e-12, rtol=0)
            record.update({f"paper_{metric}": table_min, f"workbook_{metric}": exact_min,
                           f"checkpoint_{metric}": baseline[f"author_{metric}"], f"recharge_{metric}": score,
                           f"improvement_{metric}_pct": 100 * (1 - score / table_min)})
        records.append(record)
        predictions.append(part.assign(label=label, recharge=evaluated))
        print(f"{label}: {mode}, RMSE {scores[0]:.6f}, MAPE {scores[1]:.6f}", flush=True)
    pd.DataFrame(records).to_csv(output / "liu.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "liu_test_predictions.csv", index=False)


def refit_yohannes(short_root, output, compact_path):
    protocol = json.loads((short_root / "protocol.json").read_bytes())
    frozen = json.loads(compact_path.read_bytes())
    members = set(frozen["recipes"]["profile_blend"]["weights"]) | set(frozen["recipes"]["smooth_record"]["weights"])
    seeds = sorted(int(name.removeprefix("Transformer seed ")) for name in members if name.startswith("Transformer seed "))
    config = neural.Config(**protocol["configs"]["Transformer"])
    device = torch.device(protocol["device"])
    data, _, _, _, meta = yohannes.inputs()
    splits = neural.tensors(data, device, config.window)
    rows = []
    output.mkdir()
    for seed in seeds:
        path = short_root / "checkpoints" / f"Transformer_{seed}.pth"
        if sha256(path) != frozen["checkpoint_sha256"][f"Transformer seed {seed}"]:
            raise ValueError(f"ReCharge Transformer checkpoint changed for seed {seed}")
        original = neural.CausalTransformer(config.window).to(device)
        original.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        previous = neural.infer(original, splits["test"][0]).cpu().numpy().ravel()
        fitted, state, stats = neural.train(config, seed, splits, {}, device)
        values = neural.infer(fitted, splits["test"][0]).cpu().numpy().ravel()
        new_path = output / path.name
        torch.save(state, new_path)
        observed = yohannes.metric(meta["test"].assign(prediction=values))
        archived = yohannes.metric(meta["test"].assign(prediction=previous))
        delta = float(np.max(np.abs(previous - values)))
        rows.append(dict(seed=seed, best_epoch=stats["best_epoch"], max_prediction_delta=delta,
                         archive_rmse=archived["rmse"], archive_mape=archived["mape"],
                         refit_rmse=observed["rmse"], refit_mape=observed["mape"]))
        print(f"Yohannes Transformer seed {seed}, epoch {stats['best_epoch']}, max difference {delta:.2e}",
              flush=True)
    pd.DataFrame(rows).to_csv(output / "refit.csv", index=False)


def run_yohannes(artifacts, output, refit):
    verify_commit(yohannes.AUTHOR, YOHANNES_COMMIT)
    yohannes_audit.OUT = output / "yohannes_author"
    yohannes_audit.run()
    ncm_path = output / "yohannes_recharge"
    reference = PROCESSED / "pi_ekan"
    short_root = artifacts / "xjtu_physics_matched"
    compact_path = reference / "ncm_compact_selection.json"
    ncm.run(short_root, artifacts / "xjtu_ncm_full_history", compact_path, ncm_path)
    for new, previous, keys in (("comparison.csv", "ncm_regime_comparison.csv", ["model", "regime"]),
                                ("per_cell.csv", "ncm_regime_per_cell.csv", ["model", "cell"])):
        observed = pd.read_csv(ncm_path / new).set_index(keys, verify_integrity=True).sort_index()
        saved = pd.read_csv(reference / previous).set_index(keys, verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(observed.index, saved.index)
        np.testing.assert_allclose(observed[[*METRICS, "test_rows"]], saved[[*METRICS, "test_rows"]],
                                   atol=1e-6, rtol=0)
    if refit:
        refit_yohannes(short_root, output / "yohannes_neural_refit", compact_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT, help="Directory containing the upstream and working artifacts/")
    parser.add_argument("--liu-compact-dir", type=Path,
                        help="Override the compact Liu forecast bank (default: workspace/artifacts/pikan_table71/compact_five)")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the completed replay")
    parser.add_argument("--benchmark", choices=("both", "liu", "yohannes"), default="both")
    parser.add_argument("--refit-liu", action="store_true", help="Refit the five released classical-model recipes")
    parser.add_argument("--refit-yohannes", action="store_true", help="Retrain the three selected NCM Transformers")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    artifacts = bind_inputs(args.workspace.resolve())
    compact_dir = args.liu_compact_dir or artifacts / "pikan_table71/compact_five"
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if args.benchmark in ("both", "liu"):
            run_liu(artifacts, compact_dir.resolve(), output, args.refit_liu)
        if args.benchmark in ("both", "yohannes"):
            run_yohannes(artifacts, output, args.refit_yohannes)


if __name__ == "__main__":
    main()
