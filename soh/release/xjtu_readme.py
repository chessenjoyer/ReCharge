"""Publish the pooled XJTU comparison from the released validation and test scores."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple


class HeldoutRow(NamedTuple):
    group: str
    cells: int
    cycles: int
    previous_rmse: float
    previous_mape: float
    selected_rmse: float
    selected_mape: float


def _read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _roster(repo):
    return json.loads((repo / "experiments/xjtu_pooled/results/plan.json").read_bytes())["batteries"]


def _groups(rows, groups):
    by_group = {row["group"]: row for row in rows}
    if set(by_group) != set(groups) or len(rows) != len(groups):
        raise ValueError("Expected one XJTU result per regime")
    return by_group


def _pair(row, prefix=""):
    pair = tuple(float(row[prefix + key]) for key in ("rmse_pp", "mape_pct"))
    if not all(math.isfinite(value) and value >= 0 for value in pair):
        raise ValueError(f"Invalid XJTU metrics: {pair}")
    return pair


def _mean_pairs(pairs):
    return tuple(map(mean, zip(*pairs)))


def heldout_rows(repo: Path) -> list[HeldoutRow]:
    directory = repo / "experiments/xjtu_capacity/results"
    roster = _roster(repo)
    if len(roster) != 6:
        raise ValueError("Expected six XJTU regimes in the split")
    comparison = _groups(_read(directory / "heldout_comparison.csv"), roster)
    seed_rows = _read(directory / "heldout_by_seed.csv")
    if len(seed_rows) != len(roster) * 5:
        raise ValueError("Expected five runs for each XJTU regime")
    rows = []
    for group, split in roster.items():
        row = comparison[group]
        runs = [r for r in seed_rows if r["group"] == group]
        cells, cycles = int(row["cells"]), int(row["cycles"])
        if (cells != len(split["test"]) or cycles < cells or cells < 1
                or {r["seed"] for r in runs} != set("01234")
                or any((int(r["cells"]), int(r["cycles"])) != (cells, cycles) for r in runs)):
            raise ValueError(f"Inconsistent test coverage for {group}")
        values = (*_pair(row, "previous_"), *_pair(row, "selected_"))
        scores = [(*_pair(r, "previous_"), *_pair(r, "selected_")) for r in runs]
        if not all(math.isclose(v, median(col), abs_tol=1e-12) for v, col in zip(values, zip(*scores))):
            raise ValueError(f"Test metrics differ from the median of five runs for {group}")
        rows.append(HeldoutRow(group, cells, cycles, *values))
    average = HeldoutRow("Mean", sum(r.cells for r in rows), sum(r.cycles for r in rows),
                         *map(mean, zip(*(r[3:] for r in rows))))
    return [*rows, average]


def format_number(value, digits=4):
    return f"{value:.{digits}f}"


def _count(value):
    return f"{value:,}"


def _display(pair):
    return " / ".join(map(format_number, pair))


def _highlight(pair, best):
    if pair == best:
        return f"**{_display(pair)}**"
    return " / ".join(f"**{format_number(v)}**" if v == target else format_number(v)
                      for v, target in zip(pair, best))


def _gain(old, new, digits=1):
    return (format_number(100 * (1 - new / old), digits) + "%").replace("-", "−") if old else "—"


def _wins(before, after):
    return all(a < b for a, b in zip(after, before))


def _findings(rows):
    wins = sum(_wins(r[3:5], r[5:]) for r in rows)
    losses = [r.group.removeprefix("XJTU-") for r in rows if _wins(r[5:], r[3:5])]
    note = f"Both errors fell in {wins} of {len(rows)} regimes."
    if losses:
        note += " The previous ensemble had lower errors on both metrics in " + " and ".join(losses) + "."
    return note


def update_block(path, marker, body, check):
    text = path.read_text(encoding="utf-8")
    start, end = f"<!-- {marker}:start -->", f"<!-- {marker}:end -->"
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"Missing or duplicated {marker} markers in {path}")
    before, rest = text.split(start)
    existing, after = rest.split(end)
    block = "\n\n" + body + "\n\n"
    if existing != block:
        if check:
            raise ValueError(f"{path}: {marker} differs from the released metrics")
        path.write_text(before + start + block + end + after, encoding="utf-8", newline="\n")


def _same_scores(left, right):
    return all(math.isclose(x, y, abs_tol=1e-12) for x, y in zip(left, right, strict=True))


def _training_summary(repo, rows, selection):
    roster = _roster(repo)
    separate = _groups([r for r in _read(repo / "processed_results/peng_online_selection/comparison.csv")
                        if r["group"].startswith("XJTU-")], roster)
    pooled = _groups(_read(repo / "experiments/xjtu_capacity/results/selected_by_group.csv"), roster)
    previous = _groups(_read(repo / "experiments/xjtu_pooled_physics/results/comparison.csv"), roster)
    results = []
    for row in rows:
        group = row.group
        reference = separate[group]
        if int(pooled[group]["cells_total"]) != len(roster[group]["development"]):
            raise ValueError(f"Inconsistent validation coverage for {group}")
        old_test = _pair(reference, "test_selected_")
        if not (_same_scores(_pair(previous[group], "release_"), old_test)
                and _same_scores(_pair(previous[group], "shared_"), row[3:5])):
            raise ValueError(f"Inconsistent XJTU test results for {group}")
        results.append((_pair(reference, "val_selected_"), _pair(pooled[group], "selected_"),
                        old_test, row[5:]))
    averages = tuple(map(_mean_pairs, zip(*results)))
    if not _same_scores(_pair(selection["selected"]), averages[1]):
        raise ValueError("Incorrect mean XJTU validation metrics")

    wins = sum(_wins(old, new) for _, _, old, new in results)
    gains = tuple(_gain(old, new) for old, new in zip(*averages[2:]))
    lines = [
        f"Across {sum(r.cells for r in rows)} test cells and {_count(sum(r.cycles for r in rows))} cycles, "
        f"the tuned pooled ensemble reduced mean RMSE by **{gains[0]}** and mean MAPE by **{gains[1]}** "
        f"relative to separate ensembles. Both errors fell in {wins} of {len(rows)} regimes.",
        "",
        "| Regime (test cells) | Validation, separate | Validation, pooled | Test, separate | Test, pooled | Test reduction, RMSE / MAPE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = [f"{r.group.removeprefix('XJTU-')} ({r.cells})" for r in rows]
    for label, (val_sep, val_shared, old, new) in zip([*labels, "**Mean**"], [*results, averages]):
        columns = []
        for pair in [(val_sep, val_shared), (old, new)]:
            best = tuple(map(min, zip(*pair)))
            columns.extend(_highlight(score, best) for score in pair)
        changes = " / ".join(_gain(x, y) for x, y in zip(old, new))
        lines.append(f"| {label} | {' | '.join(columns)} | {changes} |")
    return "\n".join(lines)


def _selection_summary(repo, selection):
    weights = selection["weights"]
    names = {"tabpfn": "TabPFN", "mlp": "MLP", "wang_pinn4soh": "Wang PINN4SOH",
             "filter_catboost": "CatBoost", "rbf_trend": "RBF"}
    original = json.loads((repo / "experiments/xjtu_pooled_physics/results/weights.json").read_bytes())["groups"]
    roster = _roster(repo)
    if (weights.keys() != names.keys() or not math.isclose(sum(weights.values()), 1)
            or any(w <= 0 for w in weights.values()) or selection["external_test_scored"]
            or selection["cells"] != sum(len(split["development"]) for split in roster.values())
            or any(original[g]["shared"] != weights for g in roster)):
        raise ValueError("Invalid shared ensemble or weights differ from the validation recipe")
    components = ", ".join(f"{name} {weights[key]:.0%}" for key, name in names.items())
    tagged = sum(w for key, w in weights.items() if key != "wang_pinn4soh")
    return (
        f"**Pooled ensemble.** {components}. The search on {selection['cells']} development cells covered "
        f"{selection['n_models']} models and {selection['n_alternatives']} alternative configurations. "
        f"After fixing the weights, we evaluated {selection['combinations']} combinations of settings "
        "for the five components. Both selection steps used validation results only. "
        "[Selected settings](experiments/xjtu_capacity/results/selection.json) · "
        "[Scores by regime](experiments/xjtu_capacity/results/selected_by_group.csv) · "
        "[Test results before and after tuning](experiments/xjtu_capacity/README.md)\n\n"
        f"**Regime labels.** TabPFN, MLP, CatBoost and RBF account for {tagged:.0%} of the weight "
        "and use six one-hot regime indicators. The separate ensembles also need a regime label "
        "to choose the right model at prediction time. "
        "[Experiment without regime labels](experiments/xjtu_online/README.md)."
    )


def _study_results(repo):
    root = repo / "experiments"
    wang = _read(root / "xjtu_wang_loss_ablation/results/summary.csv")
    transfer = _read(root / "xjtu_unseen_regime/results/matched_control_mode.csv")
    charge = root / "xjtu_partial_charge/results"
    scores, coverage = _read(charge / "metrics.csv"), _read(charge / "coverage.csv")

    def one(rows, **filters):
        matches = [row for row in rows if all(row[k] == v for k, v in filters.items())]
        if len(matches) != 1:
            raise ValueError(f"Expected one XJTU result for {filters}, found {len(matches)}")
        return matches[0]

    def wang_oof(variant):
        return _display(_pair(one(wang, stage="oof", endpoint="wang", variant=variant)))

    matched = one(transfer, group="macro")
    seen, unseen = (_display(_pair(matched, prefix)) for prefix in ("seen_", "unseen_"))
    lines = [
        "**Wang's PINN4SOH loss.** In three-fold cross-validation on 42 cells, the standalone network "
        f"scored {wang_oof('data')} with SoH labels alone, {wang_oof('dynamics')} with the dynamics "
        f"residual and **{wang_oof('both')}** with both penalties. Each cell carried equal weight. "
        "Both penalties reduced the network's RMSE at 30 and 60 epochs. In an ensemble with a 14% "
        "weight on PINN4SOH, RMSE fell at 30 epochs and rose slightly at 60. "
        "[Epoch controls and repeat runs on the 13 previously evaluated test cells](experiments/xjtu_wang_loss_ablation/README.md)",
        "",
        "**Transfer to unseen regimes.** On the same 42 cells, CatBoost scored "
        f"**{seen}** with other training cells from the target regime and {unseen} when that regime "
        "was excluded from training. Each pair used the same evaluation cycles, training cell count and seed (0). "
        "Each regime contributes equally to the mean. RMSE rose most in RW and 2C and fell in R3. "
        "The 13 test cells were excluded from this experiment. "
        "[Splits and transfer results](experiments/xjtu_unseen_regime/README.md)",
        "",
        "**SoH from early charging.** CatBoost uses features derived from current, voltage and elapsed "
        "time within each charge window. All windows cover the same 17,558 validation cycles from 42 cells "
        "and 5,585 test cycles from 13 cells. We computed errors per cell and then averaged across cells. "
        "Times are medians over test cycles.",
        "",
        "| Charge observed | Median test time (min) | Validation RMSE / MAPE | Test RMSE / MAPE |",
        "|---|---:|---:|---:|",
    ]
    for window, label in [("q10", "0.10 Ah"), ("q25", "0.25 Ah"), ("q50", "0.50 Ah"), ("full", "Full charge stage")]:
        common = dict(regime="ALL", window=window)
        time_row = one(coverage, **common, scope="common", split="test")
        minutes = format_number(float(time_row["time_median_s"]) / 60, digits=2)
        pairs = []
        for split in ("development_oof", "test"):
            row = one(scores, **common, cohort="common", model="CatBoost", split=split)
            pairs.append(_display(_pair(row, "macro_")))
        lines.append(f"| {label} | {minutes} | {pairs[0]} | {pairs[1]} |")
    return "\n".join(lines)


def update_xjtu_readmes(repo, check):
    *rows, avg = heldout_rows(repo)
    selection = json.loads((repo / "experiments/xjtu_capacity/results/selection.json").read_bytes())
    root = repo / "README.md"
    summary = _training_summary(repo, rows, selection)
    overview = _selection_summary(repo, selection)
    update_block(root, "xjtu-studies", _study_results(repo), check)
    update_block(root, "xjtu-training", summary, check)
    update_block(root, "xjtu-capacity", overview, check)
    lines = [
        f"Across {_count(avg.cycles)} test cycles, the tuned pooled ensemble reduced mean RMSE by "
        f"**{_gain(avg.previous_rmse, avg.selected_rmse, 2)}** and mean MAPE by "
        f"**{_gain(avg.previous_mape, avg.selected_mape, 2)}** relative to the previous pooled ensemble. "
        f"{_findings(rows)} The [validation settings and weights](https://github.com/chessenjoyer/ReCharge/"
        "blob/369c9c2/experiments/xjtu_capacity/results/selection.json) were frozen before this test.",
        "",
        "| XJTU regime | Test cells | Cycles | Previous ensemble, test RMSE / MAPE | Tuned ensemble, test RMSE / MAPE |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in [*rows, avg]:
        old, new = r[3:5], r[5:]
        best = tuple(map(min, zip(old, new)))
        label = r.group.removeprefix("XJTU-") if r is not avg else "**Mean across six regimes**"
        lines.append(f"| {label} | {r.cells} | {_count(r.cycles)} | {_highlight(old, best)} | {_highlight(new, best)} |")
    update_block(repo / "experiments/xjtu_capacity/README.md", "xjtu-heldout", "\n".join(lines), check)
