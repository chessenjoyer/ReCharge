"""Paired author and ReCharge metrics for the published README and Word report."""

import pandas as pd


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
    results["Peng · online"] = data.assign(paper_rmse=p.paper_rmse_pp)
    authors = read("full_suite/online_authors.csv")
    for key, title in [("liu", "Liu PIKAN · online"), ("wang", "Wang PINN · online")]:
        rows = authors.loc[(authors.author == key) & authors.scored]
        results[title] = paired(rows, "group", ["author_rmse_pp", "author_mape_pct"], ["online_rmse_pp", "online_mape_pct"])
    results["Zhao PGKAN · online"] = paired(read("author_refit/pgkan_online.csv"), "group",
        ["author_rmse_pp", "author_mape_pct"], ["online_rmse_pp", "online_mape_pct"])
    results["Liu PIKAN · offline"] = paired(read("full_refit/liu.csv"), "label",
        ["paper_rmse", "paper_mape"], ["recharge_rmse", "recharge_mape"])
    results["Wang PINN · offline"] = paired(read("author_refit/wang_archive.csv"), "group",
        ["wang_rmse_pp", "wang_mape_pct"], ["recharge_rmse_pp", "recharge_mape_pct"])
    y = read("yohannes_chemistries/matched_offline.csv")
    for title, base in [("среднее ошибок", "mean10_metrics"), ("ансамбль", "mean10_forecasts")]:
        results[f"Yohannes · offline · {title}"] = paired(y, "dataset",
            [base + "_rmse_pp", base + "_mape_pct"], ["rmse_pp", "mape_pct"])
    return results


def summary_rows(tables):
    for name, data in tables.items():
        means = data.mean(numeric_only=True)
        wins = ((data.our_rmse < data.author_rmse) & (data.our_mape < data.author_mape)).sum()
        yield name, means, f"{wins}/{len(data)}"
