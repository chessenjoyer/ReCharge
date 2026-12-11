"""Select the XJTU stack on development cells before reading held-out predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.xjtu_capacity.evaluate import load_variants
from experiments.xjtu_capacity.heldout import RESULTS, locked_recipe
from experiments.xjtu_frontier.stack import estimate, fit_weights
from experiments.xjtu_online.experiment import _controls, METRICS
from experiments.xjtu_pooled.protocol import GROUPS, KEY
from experiments.xjtu_pooled_physics.blend import OUT, SEEDS, load_predictions, validation_digest
from soh.metrics import pooled_scores, summarize

ROOT = Path(__file__).parent
OUTPUT = ROOT / "results"
SPANS = (1, 5, 17, 49)
PAIRS = {
    "tagged": {"transfer_pinn": .5, "tabpfn": .5},
    "blind": {"blind_curve": .5, "pooled_blind__tabpfn": .5},
}


def _merge(frame, path, validation, name=None):
    external = pd.read_csv(path).set_index(KEY, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(frame.index, external.index)
    np.testing.assert_allclose(frame.target, external.pop("target"), rtol=0, atol=1e-9)
    if validation:
        np.testing.assert_array_equal(frame.fold, external.pop("fold"))
    if name:
        external = external.rename(columns=lambda c: c.replace("transfer_pinn", name))
    return frame.join(external, validate="one_to_one")


def inputs(validation, blind=False):
    stage = "validation" if validation else "test"
    controls = _controls(validation)
    fields = ["target", "fold"] if validation else ["target"]
    names = [c for c in controls if c.startswith("pooled_blind__") and "blend" not in c]
    frame = controls[fields + names].copy()
    pinn = ROOT.parent / "xjtu_transfer_pinn"
    frame = _merge(frame, pinn / "blind" / f"{stage}.csv.gz", validation, "blind_curve")
    if blind:
        return frame

    frame = _merge(frame, pinn / "results" / f"{stage}.csv.gz", validation)
    frame = _merge(frame, ROOT.parent / "xjtu_transfer_boost/results" / f"{stage}.csv.gz", validation)
    base = load_predictions(OUT, stage)
    pd.testing.assert_index_equal(frame.index, base.index)
    np.testing.assert_allclose(frame.target, base.target, atol=1e-9, rtol=0)
    if validation:
        variants = load_variants(RESULTS, base)
    else:
        variants = pd.read_csv(RESULTS / "selected_components_test.csv.gz").set_index(KEY, verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(frame.index, variants.index)
    plan = locked_recipe()
    for model, version in plan["variants"].items():
        for suffix in ([""] if validation else [f"__s{i}" for i in SEEDS]):
            column = model + suffix
            if version == "baseline":
                frame[column] = base[column]
            else:
                frame[column] = variants[model + "__" + version if validation else column]
    return frame


def unpack(frame, seed=None):
    if seed is None:
        return frame.drop(columns="fold")
    suffix = f"__s{seed}"
    names = [n for n in frame if n.endswith(suffix)]
    return frame[["target", *names]].rename(columns=lambda c: c.removesuffix(suffix))


def metrics(frame, prediction):
    data = frame[["target"]].assign(pred=prediction)
    errors = [pooled_scores(group.target, group.pred) for _, group in data.groupby(level="group")]
    cells = [pooled_scores(cell.target, cell.pred) for _, cell in data.groupby(level=["group", "cell"])]
    cell_df = pd.DataFrame(cells, index=data.index.droplevel(-1).unique().sort_values())
    return [*np.mean(errors, axis=0), *cell_df.groupby(level="group").mean().mean()]


def select_one(blind):
    raw = inputs(True, blind=blind)
    data = unpack(raw)
    names = sorted(set(data) - {"target"})
    score_names = ["pooled_rmse", "pooled_mape", "macro_rmse", "macro_mape"]
    trials, plans = [], {}
    for span in SPANS:
        held = pd.Series(index=data.index, dtype=float)
        # Diagnostic of the stability of the stacking stage on fixed OOF forecasts.
        for fold in range(3):
            subset = raw.fold == fold
            partial = fit_weights(data.loc[~subset], names, span)
            held.loc[subset] = estimate(data.loc[subset], partial)
        plans[span] = fit_weights(data, names, span)
        forecast = estimate(data, plans[span])
        result = dict(span=span, **dict(zip(score_names, metrics(data, forecast))))
        result.update({"check_" + k: v for k, v in zip(score_names, metrics(data, held))})
        trials.append(result)
    table = pd.DataFrame(trials)
    table["objective"] = table.check_macro_rmse + table.check_macro_mape
    best = int(table.sort_values(["objective", "span"]).iloc[0].span)
    pair = {"span": 1, "level": PAIRS["blind" if blind else "tagged"]}
    return dict(validation_sha256=validation_digest(raw), chosen=plans[best], static=plans[1], pair=pair), table


def select():
    results = {}
    tables = []
    with threadpool_limits(limits=1):
        for label in ("tagged", "blind"):
            plan, validation = select_one(label == "blind")
            results[label] = plan
            tables.append(validation.assign(protocol=label))
    return results, pd.concat(tables, ignore_index=True)


def evaluate(output, plan):
    rows = []
    for blind in (False, True):
        label = "blind" if blind else "tagged"
        frame = inputs(False, blind)
        for seed in SEEDS:
            data = unpack(frame, seed)
            heads = plan[label]
            curves = {label: estimate(data, heads["chosen"]),
                      label + "_pair": estimate(data, heads["pair"]),
                      label + "_static": estimate(data, heads["static"])}
            if blind:
                curves["blind_curve"] = data.blind_curve
            else:
                curves["reference"] = estimate(data, {"span": 1, "level": locked_recipe()["weights"]})
                for name in ("charge_boost", "profile_boost", "transfer_pinn"):
                    curves[name] = data[name]
            for group, part in data.groupby(level="group"):
                for name, curve in curves.items():
                    _, scores = summarize(part.index.get_level_values("cell"), part.target, curve.loc[part.index])
                    rows.append(scores.assign(group=group, model=name, seed=seed))
    cells = pd.concat(rows, ignore_index=True)
    by_seed = cells.groupby(["group", "model", "seed"])[METRICS].mean()
    by_group = by_seed.groupby(["group", "model"]).median().unstack()
    by_group.columns = [f"{name}_{metric}" for metric, name in by_group]
    by_group = by_group.loc[list(GROUPS)]
    published = pd.read_csv(RESULTS / "heldout_comparison.csv", index_col="group")
    for metric in METRICS:
        np.testing.assert_allclose(by_group["reference_" + metric], published["selected_" + metric], rtol=0, atol=1e-10)
    by_group["peng_rmse_pp"] = pd.read_csv(OUT / "comparison.csv", index_col="group").paper_rmse_pp
    by_group.loc["macro"] = by_group.mean()
    cells.to_csv(output / "test_cells.csv", index=False)
    by_group.to_csv(output / "comparison.csv")
    print(by_group.loc["macro"].round(6).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("select", "score"), required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    lock = args.output / "plan.json"
    plan, grid = select()
    if args.stage == "select":
        lock.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        grid.to_csv(args.output / "validation.csv", index=False)
        print(grid.round(5).to_string(index=False))
    else:
        saved = json.loads(lock.read_bytes())
        if saved != plan:
            raise ValueError("Re-select on validation before scoring")
        evaluate(args.output, saved)


if __name__ == "__main__":
    main()
