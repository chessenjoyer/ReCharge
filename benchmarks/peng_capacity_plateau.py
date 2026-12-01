"""Double matched parameter budgets until source-cell validation plateaus, then refit."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from benchmarks.peng_sequence_capacity import EPOCHS, WINDOW, fit_sequence, trailing_windows
from soh.architecture_search import summarize
from soh.blend_selection import cell_bagged_weights
from soh.causal_capacity import charge_views
from soh.constants import SoHArchitecture
from soh.peng_data import article_archive, cell_rows, read_cells, source_bounds, source_folds, split_paths, targets
from soh.soh_models import fit_model, pinned_kan, predict_model
from soh.xjtu.xjtu_peng2026_benchmark import author_api


FAMILIES = ("lstm", "gru", "transformer", "kan", "kan_pi")
START = 20_000


def parameter_count(family, w, f):
    if family in ("lstm", "gru"):
        gates = 4 if family == "lstm" else 3
        return gates*w*(f+w+2) + w + 1
    if family == "transformer":
        return 8*w*w + (f+WINDOW+13)*w + 1
    inputs = WINDOW*f
    return 10*(inputs*w + w*w + w + ((2*inputs+1)*w if family == "kan_pi" else 0))


def closest_width(family, budget, features):
    step = 4 if family == "transformer" else 1
    w = step
    while parameter_count(family, w, features) < budget:
        w += step
    return min((w, max(step, w-step)), key=lambda k: abs(parameter_count(family, k, features)-budget))


def fold_data(source, query, author, seed, expected, nominal=2.):
    source_ids, cycles = cell_rows(source)
    query_ids, _ = cell_rows(query)
    if set(source_ids) & set(query_ids):
        raise ValueError("Battery overlap")
    bounds = source_bounds(source)
    x, q = [charge_views(group, *bounds)["raw"] for group in (source, query)]
    y = targets(source, nominal)
    indices, _ = author.subsample(np.arange(len(y)), y, author.context_cap, seed)
    if hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest() != expected["sample_sha256"]:
        raise ValueError("Different training context")
    return (trailing_windows(x, source_ids), y, source_ids, cycles, indices, trailing_windows(q, query_ids))


def run(family, width, fold, kan, device, seed):
    x, y, ids, cycles, indices, q = fold
    if family in ("kan", "kan_pi"):
        pi = family == "kan_pi"
        arch = SoHArchitecture("kan", width, 2, .03 if pi else 0., .3 if pi else 0.)
        model = fit_model(arch, x[indices].reshape(len(indices), -1), y[indices], ids[indices], cycles=cycles[indices],
                          epochs=EPOCHS, seed=seed, device=device, kan=kan)
        forecast = predict_model(model, q.reshape(len(q), -1))
        count = sum(p.numel() for p in model.parameters())
    else:
        forecast, count = fit_sequence(family, width, x, y, ids, indices, q, device, seed)
    if count != parameter_count(family, width, x.shape[-1]):
        raise ValueError(f"Parameter count mismatch for {family}: {count}")
    return forecast


def plot_curves(directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from soh.release.plot_style import paper_style

    scores = pd.read_csv(directory / "curve.csv")
    names = {"lstm": "LSTM", "gru": "GRU", "transformer": "Transformer", "kan": "KAN", "kan_pi": "PI-KAN"}
    with paper_style():
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5))
        for ax, (metric, unit) in zip(axes, [("macro_rmse_pp", "RMSE, п.п. SoH"), ("macro_mape_pct", "MAPE, %")], strict=True):
            for family, rows in scores.groupby("family", sort=False):
                ax.plot(rows.budget / 1000, rows[metric], marker="o", ms=4, label=names[family])
            budgets = sorted(scores.budget.unique() / 1000)
            ax.set_xscale("log", base=2)
            ax.set_xticks(budgets, [str(int(b)) for b in budgets])
            ax.set_xlabel("Бюджет параметров, тыс.")
            ax.set_ylabel(unit)
            ax.grid(axis="y", alpha=.3)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
        fig.subplots_adjust(bottom=.28, wspace=.28)
        fig.savefig(directory / "validation_curve.png")
        plt.close(fig)


def sweep(args, folds, ids, y, kan):
    predictions, log, selected = {}, [], {}
    for family in FAMILIES:
        stale, budget = 0, START
        anchor = np.inf
        while stale < 2:
            features = folds[0][1][0].shape[-1]
            width = closest_width(family, budget, features)
            path = args.output / f"{family}_{width}_oof.npy"
            output = np.full(len(y), np.nan)
            for mask, fold in folds:
                output[mask] = run(family, width, fold, kan, args.device, 0)
            if not np.isfinite(output).all():
                raise ValueError("Incomplete OOF predictions")
            np.save(path, output)
            metrics, _ = summarize(ids, y, output)
            score = np.sqrt(metrics["macro_rmse_pp"] * metrics["macro_mape_pct"])
            if score <= .98*anchor:
                anchor, stale = score, 0
            else:
                stale += 1
            predictions[family, width] = output
            log.append(dict(family=family, budget=budget, width=width, parameters=parameter_count(family, width, features),
                            **metrics, score=score, doublings_without_gain=stale))
            pd.DataFrame(log).to_csv(args.output / "curve.csv", index=False)
            print(f"{family} {width=} {budget=} {score=:.4f} {stale=}", flush=True)
            budget *= 2
        rows = [r for r in log if r["family"] == family]
        best = min(rows, key=lambda r: r["score"])
        selected[family] = best["width"]
    mat = np.column_stack([predictions[f, selected[f]] for f in FAMILIES])
    valid = np.isfinite(y) & (y > 0)
    weights = (cell_bagged_weights(mat[valid], y[valid], ids[valid]) if len(np.unique(ids[valid])) >= 3
               else np.full(len(FAMILIES), 1/len(FAMILIES)))
    return dict(widths=selected, weights=dict(zip(FAMILIES, weights, strict=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("sources", "reference", "output"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    directory = args.sources / "peng_srl_soh"
    author = author_api(directory.resolve())
    record = article_archive(directory)[0]["XJTU-2C"]
    paths, test_paths = split_paths(args.sources/"wang_pinn4soh_full/data", "XJTU", 0, record, author)
    cells = read_cells(paths, record, author)
    ids, _ = cell_rows(cells)
    y = targets(cells, 2.)
    lock = json.loads((args.reference/"selection.json").read_bytes())
    kan = pinned_kan(args.sources/"pikan")
    folds = []
    for (source, valid), expected in zip(source_folds(cells), lock["folds"], strict=True):
        for group, name in ((source, "source"), (valid, "valid")):
            if [c.cell_id for c in group] != expected[name]:
                raise ValueError("Different validation fold")
        mask = np.isin(ids, expected["valid"])
        np.testing.assert_array_equal(ids[mask], cell_rows(valid)[0])
        folds.append((mask, fold_data(source, valid, author, 0, expected)))
    plan = sweep(args, folds, ids, y, kan)
    freeze = args.output/"selection.json"
    if freeze.exists() and json.loads(freeze.read_bytes()) != plan:
        raise ValueError("Selection changed; rerun in a fresh directory")
    freeze.write_text(json.dumps(plan, indent=2)+"\n", encoding="utf8")
    test = read_cells(test_paths, record, author)
    test_ids, rows = cell_rows(test)
    truth = targets(test, 2.)
    contexts = json.loads((args.reference/"contexts.json").read_bytes())
    results, details = [], []
    for seed in range(5):
        fold = fold_data(cells, test, author, seed, contexts[str(seed)])
        forecasts = {f: run(f, plan["widths"][f], fold, kan, args.device, seed) for f in FAMILIES}
        forecasts["equal_blend"] = np.mean(list(forecasts.values()), axis=0)
        forecasts["weighted_blend"] = sum(plan["weights"][f]*forecasts[f] for f in FAMILIES)
        predictions = pd.DataFrame(dict(cell=test_ids, original_row=rows, target=truth, **forecasts))
        predictions.to_csv(args.output/f"test_predictions_{seed}.csv.gz", index=False)
        for model, pred in forecasts.items():
            metrics, detail = summarize(test_ids, truth, pred)
            results.append(dict(model=model, seed=seed, **metrics))
            details.append(detail.assign(model=model, seed=seed))
        print(f"Scored five families, test context {seed}", flush=True)
    scores = pd.DataFrame(results)
    scores.to_csv(args.output/"test_by_seed.csv", index=False)
    pd.concat(details).to_csv(args.output/"test_by_battery.csv", index=False)
    summary = scores.groupby("model")[["macro_rmse_pp", "macro_mape_pct"]].median().sort_values("macro_rmse_pp")
    summary.to_csv(args.output/"test.csv")
    plot_curves(args.output)
    print(summary)


if __name__ == "__main__":
    main()
