"""Check Peng's online scores, physical models, filter controls and stacked ensembles."""

import json
import math
from statistics import mean, median

from soh.release.check_common import MODEL_LIMIT, ROOT, equal, read_rows, verify


def check_peng_online():
    directory = ROOT / "architecture_search"
    summary = read_rows(directory / "peng_online_comparison.csv")
    by_cell = read_rows(directory / "peng_online_cells.csv")
    weights = read_rows(directory / "peng_causal_weights.csv")
    verify(len(summary) == len({row["unit"] for row in summary}) == 11, "Peng unit count differs")
    verify(sum(int(row["cycles"]) for row in summary) == 68119, "Peng test cycle count differs")
    verify(sum(int(row["test_cells"]) for row in summary) == 82, "Peng test cell count differs")
    for row in summary:
        unit = row["unit"]
        blend = [w for w in weights if w["unit"] == unit]
        verify(0 < len(blend) <= MODEL_LIMIT and equal(sum(float(w["weight"]) for w in blend), 1),
               f"Invalid blend in {unit}")
        for name in ("original", "causal", "tabpfn"):
            selected = [r for r in by_cell if r["unit"] == unit and r["model"] == name]
            keys = {(r["seed"], r["cell"]) for r in selected}
            verify(len(keys) == len(selected) == 5 * int(row["test_cells"]), f"Invalid cell keys in {unit}/{name}")
            for metric in ("rmse_pp", "mape_pct"):
                seeds = [mean(float(r[metric]) for r in selected if int(r["seed"]) == s) for s in range(5)]
                verify(equal(median(seeds), row[f"{name}_{metric}"]), f"Wrong {metric} in {unit}/{name}")


def check_peng_physics(root=ROOT):
    """Reconcile the 19 physical variants and four filter controls at the same group/seed keys."""
    physics = root / "peng_physics_final"
    damage = root / "peng_damage_filter"
    reference = {r["unit"]: r for r in read_rows(root / "full_suite/peng_article_refit.csv")}
    plans = json.loads((physics / "plans.json").read_bytes())
    filters = json.loads((damage / "plans.json").read_bytes())
    protocol = json.loads((damage / "protocol.json").read_bytes())
    seeds = protocol["seeds"]
    verify(len(reference) == 11 and reference.keys() == plans.keys() == filters.keys() and seeds == list(range(5)),
           "Wrong Peng physics groups, seeds or validation plans")
    models = {"neighbour_transfer", "pohlmann_gp", "additive_charge_gp", "exposure_damage",
              "neural_exposure", "physical_mean_gp"}
    methods = models | {m + "_alone" for m in models} | {
        "holt", "selected", "temporal", "bias", "observer", "exposure_without_recovery", "exposure_unconstrained"}
    columns = ("macro_rmse_pp", "macro_mape_pct")

    def scores(path, methods):
        table = {}
        rows = read_rows(path)
        verify(rows and rows[0].keys() == {"group", "seed", "method", "scored_rows", *columns},
               f"{path}: unexpected score columns")
        for r in rows:
            key = r["group"], int(r["seed"]), r["method"]
            values = tuple(float(r[c]) for c in columns)
            verify(key not in table and all(math.isfinite(v) and v >= 0 for v in values),
                   f"{path.name}: duplicate key or invalid error at {key}")
            verify(r["group"] in reference and int(r["scored_rows"]) == int(reference[r["group"]]["test_cycles"]),
                   f"{path.name}: test cycle count differs at {key}")
            table[key] = values
        verify(table.keys() == {(g, s, m) for g in reference for s in seeds for m in methods},
               f"{path}: missing or unexpected group, seed or method")
        return table

    def compare(values, expected, label):
        verify(all(equal(a, b) for a, b in zip(values, expected, strict=True)), f"Peng {label}: metrics differ")

    def medians(table, group, method):
        return tuple(median(v) for v in zip(*(table[group, s, method] for s in seeds), strict=True))

    experiments = scores(physics / "by_seed.csv", methods)
    final = scores(damage / "by_seed.csv", {"base", "selected"})
    controls = scores(damage / "controls_by_seed.csv", {"base", "selected", "free_level", "gain_matched_ema"})
    comparison = read_rows(physics / "comparison.csv")
    verify(len(comparison) == len(reference) and {r["group"] for r in comparison} == reference.keys(),
           "Incomplete Peng physics comparison")
    for r in comparison:
        group = r["group"]
        plan = plans[group]
        winner = plan["selected"]
        verify(plan.keys() == models | {"base", "selected", "bias", "temporal", "observer"},
               f"{group}: incomplete physical selection plan")
        risks = {"holt": 0., **{m: p["risk"] for m, p in plan.items() if m not in ("base", "selected")}}
        verify(all(math.isfinite(v) for v in risks.values()) and winner == r["choice"] and
               risks[winner] == min(risks.values()), f"{group}: wrong validation winner")
        compare((r["author_rmse"], r["author_mape"]),
                (reference[group]["refit_rmse_pp"], reference[group]["refit_mape_pct"]), f"{group} author")
        for method in methods:
            prefix = "filter" if method == "holt" else method
            compare(medians(experiments, group, method), (r[prefix+"_rmse"], r[prefix+"_mape"]), f"{group}/{method}")
        params, risk = filters[group]["params"], filters[group]["risk"]
        verify((params is None and risk == 0) or (params in protocol["grid"] and risk < 0),
               f"{group}: invalid filter plan")
        for seed in seeds:
            best = experiments[group, seed, winner]
            compare(experiments[group, seed, "selected"], best, f"{group}/{seed} physical winner")
            compare(final[group, seed, "base"], best, f"{group}/{seed} filter baseline")
            for method in ("base", "selected"):
                compare(controls[group, seed, method], final[group, seed, method], f"{group}/{seed}/{method}")
            if params is None:
                for method in ("selected", "free_level", "gain_matched_ema"):
                    compare(controls[group, seed, method], best, f"{group}/{seed}/{method} identity")

    summary = read_rows(damage / "by_group.csv")
    verify(len(summary) == 2 * len(reference) and
           {(r["group"], r["method"]) for r in summary} == {(g, m) for g in reference for m in ("base", "selected")},
           "Incomplete Peng filter summary")
    for r in summary:
        compare(medians(final, r["group"], r["method"]), (r[c] for c in columns), f"{r['group']}/{r['method']} median")
    report = (damage / "README.md").read_text(encoding="utf-8").replace("**", "")
    labels = {"base": "Исходный ансамбль", "gain_matched_ema": "Обычная EMA",
              "selected": "Два состояния, уровень может только снижаться",
              "free_level": "Два состояния, уровень может расти и снижаться"}
    for method, label in labels.items():
        means = [mean(v) for v in zip(*(medians(controls, g, method) for g in reference), strict=True)]
        displayed = " / ".join(f"{v:.6f}".replace(".", ",") for v in means)
        lines = [line for line in report.splitlines() if line.startswith(f"| {label} |")]
        verify(len(lines) == 1 and lines[0].endswith(f"| {displayed} |"), f"Wrong reported Peng average for {method}")


def check_peng_stacking(directory):
    by_seed = read_rows(directory / "peng_cell_by_seed.csv")
    summary = read_rows(directory / "peng_cell_medians.csv")
    records = {(r["unit"], r["model"], int(r["seed"])): r for r in by_seed}
    keys = {(r["unit"], r["model"]) for r in summary}
    verify(len(by_seed) == len(records) == 165 and len(summary) == len(keys) == 33,
           "Missing Peng stacking unit, model or seed")
    models = {"heldout_single", "heldout_blend", "cell_stack"}
    tuned = {r["unit"]: r for r in read_rows(ROOT / "architecture_search/peng_tuned_comparison.csv")}
    verify(keys == {(g, m) for g in tuned for m in models}, "Unexpected Peng comparison roster")
    locks = json.loads((directory / "peng_cell_weights.json").read_bytes())
    verify(len(locks) == len(tuned) == len({r["unit"] for r in locks}) == 11, "Wrong number of frozen stacking plans")
    for plan in locks:
        w = list(plan["models"].values())
        verify(plan["unit"] in tuned and 1 <= len(w) <= MODEL_LIMIT and min(w) > 0 and equal(sum(w), 1),
               "Invalid frozen stacking plan")
    for row in summary:
        unit, model = row["unit"], row["model"]
        for key in ("macro_rmse_pp", "macro_mape_pct"):
            values = [float(records[unit, model, seed][key]) for seed in range(5)]
            verify(all(math.isfinite(v) and v >= 0 for v in values) and equal(median(values), row[key]),
                   f"{unit}/{model}: incorrect summary {key}")
            if model != "cell_stack":
                field = model.removeprefix("heldout_") + "_" + key.removeprefix("macro_")
                verify(math.isclose(float(tuned[unit][field]), median(values), abs_tol=2e-7, rel_tol=0),
                       f"{unit}: published stacking comparison disagrees with refit metrics")
