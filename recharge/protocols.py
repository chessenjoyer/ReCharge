"""Build the protocol tables for CSV, Word and Markdown from a single set of scores."""

import json

import numpy as np
import pandas as pd

from results_analysis_code import published_table as publication
from results_analysis_code.article_tables import article_blends, article_tables, blend_text
from soh.constants import MAX_ENSEMBLE_MODELS, PROCESSED_RESULTS
from soh.metrics import pool_error_summaries
from soh.peng.ensemble import component_count


REPORT_SECTIONS = {
    "Online": [
        ("Peng · online", "Peng · GBDT / TabPFN"),
        ("Liu PIKAN · online", "Liu · PIKAN"),
        ("Wang PINN · online", "Wang · PINN4SOH"),
        ("Zhao PGKAN · online", "Zhao · PGKAN"),
        ("Yohannes · online · до заряда", "Yohannes · PI-EKAN, до заряда"),
        ("Yohannes · online · после заряда", "Yohannes · PI-EKAN, после заряда"),
    ],
    "Offline": [
        ("Liu PIKAN · offline", "Liu · PIKAN"),
        ("Wang PINN · offline", "Wang · PINN4SOH"),
        ("Yohannes · offline · среднее ошибок", "Yohannes · PI-EKAN"),
    ],
}


def overall_scores(groups):
    """Pool validation cycles across groups, but preserve equal test-group weighting."""
    counts = groups.validation_rows.to_numpy(dtype=float)
    if not np.isfinite(counts).all() or (counts <= 0).any():
        raise ValueError("Missing validation cycle counts")
    total = groups.mean(numeric_only=True, skipna=False)
    for column in groups.filter(regex="_val_rmse$"):
        mate = column.removesuffix("_rmse") + "_mape"
        parts = pd.DataFrame({"rows": counts, "rmse_pp": groups[column], "mape_pct": groups[mate]})
        if np.isfinite(parts).all().all():
            pooled = pool_error_summaries(parts)
            total[column], total[mate] = pooled.rmse_pp, pooled.mape_pct
    return total


def attach_singles(tables, files=PROCESSED_RESULTS):
    folder = files / "selections"
    sources = pd.concat([pd.read_csv(folder / name) for name in ("article_singles.csv", "offline_single.csv")])
    if not sources.validation_aggregation.eq("pooled_cycles").all():
        raise ValueError("Recompute single-model validation over all held-out cycles")
    sources = sources.rename(columns={"model": "single_model", "filter": "single_filter", "rmse_pp": "single_rmse", "mape_pct": "single_mape",
                                     "validation_rmse_pp": "single_val_rmse", "validation_mape_pct": "single_val_mape"})
    key = ["protocol", "group"]
    extra = pd.read_csv(folder / "protocol_validation.csv")
    peng = pd.read_csv(folder / "peng_author_validation.csv").assign(protocol="Peng · online")
    if len(peng) != 11 or not np.isfinite(peng[["author_val_rmse", "author_val_mape"]]).all().all():
        raise ValueError("Missing validation of Peng's model on held-out development cells")
    extra = pd.concat([extra, peng]).set_index(key, verify_integrity=True)
    sources = sources.set_index(key, verify_integrity=True)
    if not extra.index.isin(sources.index).all():
        raise ValueError("Unexpected validation groups")
    for col in ["our_val_rmse", "our_val_mape", "author_val_rmse", "author_val_mape", "validation_rows"]:
        prior = sources[col]
        supplied = extra[col].reindex(sources.index)
        overlap = prior.notna() & supplied.notna()
        np.testing.assert_allclose(prior[overlap], supplied[overlap], atol=1e-6, rtol=0)
        sources[col] = np.where(prior.notna(), prior, supplied)
    sources = sources.reset_index()
    for name, table in tables.items():
        single = sources.loc[sources.protocol.eq(name), ["group", "single_model", "single_rmse", "single_mape",
            "single_val_rmse", "single_val_mape", "author_val_rmse", "author_val_mape", "our_val_rmse", "our_val_mape", "validation_rows", "single_filter"]]
        if set(single.group) != set(table.group) or single.iloc[:, :6].isna().any().any():
            raise ValueError(f"{name}: missing paired single-model results")
        tables[name] = table.merge(single, on="group", validate="one_to_one")


def peng_recipe(weights, processing):
    recipe = blend_text(weights)
    if processing.get("holt_span", 1) > 1:
        recipe += f"<br>Холт ({processing['holt_span']})"
    if lag := processing.get("lag_correction"):
        direction = ", только при снижении" if lag["downward_only"] else ""
        recipe += f"<br>EMA с поправкой на запаздывание ({lag['span']}{direction})"
    if processing.get("damage_filter"):
        recipe += "<br>Фильтр износа и восстановления"
    return recipe


def selected_peng(reference, files=PROCESSED_RESULTS):
    """Load the selected forecasts, pooled validation, model weights and causal filters."""
    folder = files / "peng_cnn_blend"
    data = pd.read_csv(folder / "by_group.csv").set_index("group", verify_integrity=True)
    plans = json.loads((folder / "plans.json").read_bytes())
    if set(reference.group) != set(data.index) or set(data.index) != set(plans) or len(data) != 11:
        raise ValueError("Incomplete Peng CNN comparison")
    data = data.loc[reference.group]
    metrics = ["peng_rmse_pp", "peng_mape_pct", "current_rmse_pp", "current_mape_pct"]
    np.testing.assert_allclose(data[metrics], reference[["author_rmse", "author_mape", "our_rmse", "our_mape"]],
                               atol=2e-6, rtol=0)
    if not np.isfinite(data[["selected_rmse_pp", "selected_mape_pct"]]).all().all():
        raise ValueError("Missing selected Peng CNN metrics")
    current = reference.set_index("group", verify_integrity=True).drop(
        columns=["weights", "postprocessing", "paper_rmse"], errors="ignore")
    val = pd.read_csv(folder / "by_group_validation.csv").set_index("group", verify_integrity=True)
    if set(val.index) != set(data.index) or not val.validation_rows.gt(0).all():
        raise ValueError("Incomplete pooled Peng validation")
    val = val.loc[data.index]
    np.testing.assert_array_equal(val.validation_rows, current.validation_rows)
    np.testing.assert_allclose(val[["current_val_rmse", "current_val_mape"]],
                               current[["our_val_rmse", "our_val_mape"]], rtol=0, atol=1e-8)
    if not np.isfinite(val[["selected_val_rmse", "selected_val_mape"]]).all().all():
        raise ValueError("Missing selected Peng validation metrics")
    current["our_rmse"], current["our_mape"] = data.selected_rmse_pp, data.selected_mape_pct
    current["our_val_rmse"], current["our_val_mape"] = val.selected_val_rmse, val.selected_val_mape
    recipes = {}
    for group in data.index:
        plan = plans[group]["selected"]
        weights = plan["weights"]
        count = component_count(weights)
        if count != plan["model_count"] or not 1 <= count <= MAX_ENSEMBLE_MODELS:
            raise ValueError(f"Incorrect number of model heads for {group}")
        recipes[group] = peng_recipe(weights, plan["postprocessing"])
    return current.reset_index(), recipes


def peng_online_methods(released, files):
    """Apply the validation-selected method and keep the original singleton comparator."""
    folder = files / "peng_online_selection"
    if not folder.exists():
        return released
    table, previous = released
    groups = table.set_index("group", verify_integrity=True).copy()
    scores = pd.read_csv(folder / "comparison.csv").set_index("group", verify_integrity=True)
    plans = json.loads((folder / "plans.json").read_bytes())
    if set(groups.index) != set(scores.index) or set(groups.index) != set(plans):
        raise ValueError("Incomplete Peng online method comparison")
    scores = scores.loc[groups.index]
    metrics = ["our_val_rmse", "our_val_mape", "our_rmse", "our_mape"]
    def columns(role):
        return [f"{split}_{role}_{key}" for split in ("val", "test") for key in ("rmse_pp", "mape_pct")]
    np.testing.assert_allclose(groups[metrics], scores[columns("current")], atol=2e-6, rtol=0)
    if not np.isfinite(scores[columns("selected")]).all().all():
        raise ValueError("Missing selected Peng scores")
    groups[metrics] = scores[columns("selected")].to_numpy()
    recipes = dict(previous)
    for group, entry in plans.items():
        method, cfg = entry["method"], entry["config"]
        if scores.at[group, "method"] != method:
            raise ValueError(f"{group}: method differs from the frozen validation plan")
        if method == "current":
            continue
        if method == "peng_conditional_blend":
            regions = {"all": "все циклы", "below": "низкий SoH", "above": "высокий SoH"}
            who = "медиана компонент" if cfg["expert"] == "median" else cfg["expert"]
            detail = f"{who}, доля до {cfg['share']:.0%} ({regions[cfg['region']]})"
        elif method == "peng_innovation_filter":
            when = "с учётом разногласия моделей" if cfg["gate"] == "disagreement" else "на каждом цикле"
            detail = f"локальный тренд, блок {cfg['block']}, доля {cfg['strength']:.0%} {when}"
        else:
            # Trained challengers supply the complete, capped and renormalised ensemble.
            weights = cfg["weights"]
            if not 1 <= component_count(weights) <= MAX_ENSEMBLE_MODELS:
                raise ValueError(f"{group}: invalid ensemble size")
            recipes[group] = peng_recipe(weights, cfg.get("postprocessing", {}))
            detail = "доли зафиксированы по валидации"
        recipes[group] += "<br>" + detail
    return groups.reset_index(), recipes


def selected_zhao(released, files):
    """Apply the validation-locked residual blend to the archived Zhao comparison."""
    folder = files / "pgkan_age_residual"
    if not folder.exists():
        return released
    groups, base_recipes = released
    current = groups.set_index("group", verify_integrity=True).copy()
    recipes = dict(base_recipes)
    scores = pd.read_csv(folder / "comparison.csv").set_index("group", verify_integrity=True)
    valid = pd.read_csv(folder / "validation.csv").set_index(["group", "share"], verify_integrity=True)
    plans = json.loads((folder / "plans.json").read_bytes())
    cohort = pd.read_csv(files / "author_refit/pgkan_online.csv").set_index("group", verify_integrity=True)
    keys = set(current.index)
    if any(set(source) != keys for source in (plans, scores.index, valid.index.get_level_values("group"), cohort.index)):
        raise ValueError("Zhao result groups do not match the reference protocol")
    metrics = ["our_val_rmse", "our_val_mape", "our_rmse", "our_mape"]
    score_columns = {method: [f"{split}_{method}_{metric}" for split in ("val", "test")
                             for metric in ("rmse_pp", "mape_pct")] for method in ("selected", "current")}
    families = {"KAN": "kan", "PI-KAN": "kan_pi", "LSTM": "lstm", "GRU": "gru", "Transformer": "transformer"}
    for group, plan in plans.items():
        row = scores.loc[group]
        share, weights = plan["share"], plan["weights"]
        if row.share != share or weights.get("age_spline_boost", 0.) != share:
            raise ValueError(f"{group}: test results use a different share from the validation plan")
        selected = row[score_columns["selected"]].to_numpy(dtype=float)
        if not np.isfinite(selected).all() or (selected < 0).any():
            raise ValueError(f"{group}: invalid selected RMSE or MAPE")
        baseline = current.loc[group, metrics].to_numpy(dtype=float)
        np.testing.assert_allclose(row[score_columns["current"]].to_numpy(dtype=float), baseline, rtol=0, atol=1e-6)
        check = valid.loc[group, share]
        if check.rows != current.at[group, "validation_rows"] or (row.test_rows, row.test_cells) != (
                cohort.at[group, "matched_cycles"], cohort.at[group, "test_cells"]):
            raise ValueError(f"{group}: the validation or test cohort changed")
        np.testing.assert_allclose(selected[:2], [check.rmse_pp, check.mape_pct], rtol=0, atol=1e-8)
        if share == 0:
            np.testing.assert_allclose(selected, baseline, rtol=0, atol=1e-6)
            continue
        # The two fitted stages form one additive predictor with one outer weight.
        if len(weights) + 1 > MAX_ENSEMBLE_MODELS:
            raise ValueError(f"{group}: residual blend exceeds the fitted-model budget")
        names = {families.get(n.partition(" (ширина ")[0], n): n for n in json.loads(current.at[group, "weights"])}
        names["age_spline_boost"] = "сплайновый Ridge + HistGB по остаткам"
        displayed = {names[n]: w for n, w in weights.items()}
        recipes[group] = blend_text(displayed)
        current.loc[group, metrics] = selected
        current.at[group, "weights"] = json.dumps(displayed, ensure_ascii=False)
    return current.reset_index(), recipes


def released_protocols(files):
    tables = article_tables(files)
    blends = article_blends(tables, files)
    attach_singles(tables, files)
    publication.attach(tables, files / "selections/published_article_metrics.csv")
    wang = "Wang PINN · offline"
    tables[wang] = publication.wang_test_scores(tables[wang], files / "selections/wang_paper_scoring.csv")
    return {name: (groups, blends[name]) for name, groups in tables.items()}


def report_protocols(files=PROCESSED_RESULTS, *, released=None):
    """Return the nine current protocol tables and recipes in publication order."""
    if released is None:
        released = released_protocols(files)
    current = {name: released[name] for comparisons in REPORT_SECTIONS.values() for name, _ in comparisons}
    name = "Peng · online"
    current[name] = peng_online_methods(selected_peng(current[name][0], files), files)
    name = "Zhao PGKAN · online"
    current[name] = selected_zhao(current[name], files)
    return current
