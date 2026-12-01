"""Paired author and ReCharge metrics for the published README and Word report."""

import json

import numpy as np
import pandas as pd

from soh.release.summary import read_best_observed


def article_tables(root):
    def read(path):
        return pd.read_csv(root / path)

    def paired(data, group, author, recharge):
        cols = [group, *author, *recharge]
        values = data[cols].copy()
        values.columns = ["group", "author_rmse", "author_mape", "our_rmse", "our_mape"]
        if values.group.duplicated().any() or values.iloc[:, 1:].isna().any().any():
            raise ValueError("Missing or duplicate article comparison")
        return values

    p = read("full_suite/peng_article_refit.csv")
    results = {}
    # The publication provides RMSE. The paired MAPE comparison uses our author-code refit.
    data = paired(p, "unit", ["refit_rmse_pp", "refit_mape_pct"], ["tabm_stack_rmse_pp", "tabm_stack_mape_pct"])
    results["Peng · online"] = data.assign(paper_rmse=p.paper_rmse_pp, author_model=p.paper_model)
    authors = read("full_suite/online_authors.csv")
    for key, title in [("liu", "Liu PIKAN · online"), ("wang", "Wang PINN · online")]:
        rows = authors.loc[(authors.author == key) & authors.scored]
        model = "PIKAN (opt)" if key == "liu" else "PINN4SOH"
        results[title] = paired(rows, "group", ["author_rmse_pp", "author_mape_pct"], ["online_rmse_pp", "online_mape_pct"]).assign(author_model=model)
    results["Zhao PGKAN · online"] = paired(read("author_refit/pgkan_online.csv"), "group",
        ["author_rmse_pp", "author_mape_pct"], ["online_rmse_pp", "online_mape_pct"]).assign(author_model="PGKAN")
    liu = paired(read("full_refit/liu.csv"), "label",
        ["paper_rmse", "paper_mape"], ["recharge_rmse", "recharge_mape"])
    table71 = root / "published_table71.csv"
    if not table71.is_file():
        # A fresh refit directory can contain only generated metrics; the article table is fixed.
        from soh.constants import PROCESSED_RESULTS
        table71 = PROCESSED_RESULTS / "published_table71.csv"
    paper = pd.read_csv(table71)
    paper["label"] = [dataset if pd.isna(batch) else f"{dataset}_B{int(batch)}"
                      for dataset, batch in zip(paper.dataset, paper.batch, strict=True)]
    models = []
    for row in liu.itertuples():
        winners = []
        for metric in ("RMSE", "MAPE"):
            group = paper[(paper.label == row.group) & (paper.metric == metric)]
            # table_value is the precision printed by Liu. Keep all ties at that precision.
            best = group.loc[group.table_value == group.table_value.min()]
            if best.empty or not best.converted_value.sub(getattr(row, "author_" + metric.lower())).abs().lt(1e-10).all():
                raise ValueError(f"Liu table 7.1 disagrees with {row.group} {metric}")
            winners.append(", ".join(best.model))
        models.append(winners[0] if winners[0] == winners[1] else f"RMSE — {winners[0]}<br>MAPE — {winners[1]}")
    results["Liu PIKAN · offline"] = liu.assign(author_model=models)
    results["Wang PINN · offline"] = paired(read("author_refit/wang_archive.csv"), "group",
        ["wang_rmse_pp", "wang_mape_pct"], ["recharge_rmse_pp", "recharge_mape_pct"]).assign(author_model="PINN4SOH")
    y = read("yohannes_chemistries/matched_offline.csv")
    for title, base in [("среднее ошибок", "mean10_metrics"), ("ансамбль", "mean10_forecasts")]:
        results[f"Yohannes · offline · {title}"] = paired(y, "dataset",
            [base + "_rmse_pp", base + "_mape_pct"], ["rmse_pp", "mape_pct"]).assign(author_model="IAW-PI-EKAN × 10")
    if not (root / "online_neural_blends/comparisons.csv").exists():
        return results
    extension = read("online_neural_blends/comparisons.csv")
    for name, rows in extension.groupby("protocol", sort=False):
        if " · online" not in name:
            continue
        if name in results and set(results[name].group) != set(rows.group):
            raise ValueError(f"Online neural comparison lost groups in {name}")
        data = paired(rows, "group", ["author_rmse", "author_mape"], ["our_rmse", "our_mape"])
        data = data.assign(author_model=rows.author_model, weights=rows.weights)
        if name == "Peng · online":
            data["paper_rmse"] = rows.author_paper_rmse
        results[name] = data
    return results


def summary_rows(tables):
    for name, data in tables.items():
        means = data.mean(numeric_only=True)
        wins = ((data.our_rmse < data.author_rmse) & (data.our_mape < data.author_mape)).sum()
        yield name, means, f"{wins}/{len(data)}"


def blend_text(weights):
    if not weights or any(v <= 0 for v in weights.values()) or not np.isclose(sum(weights.values()), 1, rtol=0, atol=1e-5):
        raise ValueError("Expected positive model weights summing to one")
    parts = []
    for name, weight in sorted(weights.items(), key=lambda item: -item[1]):
        percent = f"{100 * weight:.2f}".rstrip("0").rstrip(".").replace(".", ",")
        parts.append(f"`{name}` {percent}%")
    return " + ".join(parts)


def article_blends(tables, root):
    peng = json.loads((root / "peng_tabm/weights.json").read_bytes())
    recipes = {row["label"]: row["components"] for row in read_best_observed()}
    # Wang's archive comparison scores the same liu_test_predictions on Wang's matched rows.
    blends = {"Liu PIKAN · offline": recipes, "Wang PINN · offline": recipes,
              "Peng · online": {row["unit"]: blend_text(row["cell_bagged"]) for row in peng}}
    author_rows = pd.read_csv(root / "full_suite/online_authors.csv").query("scored")
    for author, title in [("liu", "Liu PIKAN · online"), ("wang", "Wang PINN · online")]:
        blends[title] = {r.group: blend_text(json.loads(r.online_weights))
                         for r in author_rows[author_rows.author == author].itertuples()}
    pgkan = pd.read_csv(root / "author_refit/pgkan_online.csv")
    blends["Zhao PGKAN · online"] = {r.group: blend_text(json.loads(r.weights)) for r in pgkan.itertuples()}
    yohannes = pd.read_csv(root / "yohannes_chemistries/matched_offline.csv")
    labels = {"spline": "PLS + сплайны", "ridge": "квадратичный Ridge", "rbf": "PLS + RBF"}
    chemistries = {r.dataset: blend_text({labels.get(k, k): v["weight"] for k, v in json.loads(r.composition).items()})
                   for r in yohannes.itertuples()}
    for ref in ("среднее ошибок", "ансамбль"):
        blends[f"Yohannes · offline · {ref}"] = chemistries
    for title, frame in tables.items():
        if "weights" in frame:
            blends[title] = {r.group: blend_text(json.loads(r.weights)) for r in frame.itertuples()}
        if set(frame.group) != set(blends[title]):
            raise ValueError(f"Model composition does not match the evaluated groups for {title}")
    return blends


def number(x):
    return f"{x:.3f}".replace(".", ",")


def peng_cohort():
    from soh.constants import PROCESSED_RESULTS

    src = pd.read_csv(PROCESSED_RESULTS / "architecture_search/peng_tuned_comparison.csv").set_index("unit", verify_integrity=True)
    if len(src) != 11 or src.cycles.sum() != 68119 or src.test_cells.sum() != 82:
        raise ValueError("Unexpected strict-online cohort")
    return src
