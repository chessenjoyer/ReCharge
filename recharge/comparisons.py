"""Recalculate published controls and assemble the per-paper comparison files."""

import pandas as pd

from benchmarks import wang_archive
from results_analysis_code import published_table
from soh.constants import PROCESSED_RESULTS
from recharge.protocols import overall_scores, report_protocols
from recharge.verification import verify_outputs


def archive_averages(output):
    """Recalculate the archive controls at the finest saved level for each comparison."""
    _wang_runs(output)
    _yohannes_runs(output)
    _zhao_cells(output)


def _wang_runs(output):
    wang = PROCESSED_RESULTS / "author_refit"
    runs = pd.read_csv(wang / "wang_archive_runs.csv")
    if any(set(g.experiment) != set(range(1, 11)) or len(g) != 10 for _, g in runs.groupby("group")):
        raise ValueError("Missing or repeated Wang experiment")
    wang_archive.summarize_runs(runs).to_csv(output / "wang_archive.csv")
    verify_outputs(output, wang, ["wang_archive.csv"])



def _yohannes_runs(output):
    metrics = ["rmse_pp", "mape_pct"]
    yohannes = PROCESSED_RESULTS / "yohannes_chemistries"
    data = pd.read_csv(yohannes / "archive.csv")
    runs = data[data.run.str.isdigit()].set_index(["dataset", "run"], verify_integrity=True).sort_index()
    published = pd.read_csv(yohannes / "matched_offline.csv").set_index("dataset", verify_integrity=True)
    expected = pd.MultiIndex.from_product([published.index, list(map(str, range(1, 11)))], names=runs.index.names)
    pd.testing.assert_index_equal(runs.index, expected.sort_values())
    mean = runs.groupby("dataset")[metrics].mean().add_prefix("mean10_metrics_")
    pd.testing.assert_frame_equal(mean, published.loc[mean.index, mean.columns], rtol=0, atol=1e-8)
    mean.to_csv(output / "yohannes_archive.csv")



def _zhao_cells(output):
    metrics = ["rmse_pp", "mape_pct"]
    zhao = PROCESSED_RESULTS / "pgkan_age_residual"
    cells = pd.read_csv(zhao / "test_cells.csv").set_index(["group", "method", "cell"], verify_integrity=True)
    published = pd.read_csv(zhao / "comparison.csv").set_index("group", verify_integrity=True)
    expected_cells = cells.xs("current", level="method").rows.sort_index()
    for method in ("candidate", "selected"):
        pd.testing.assert_series_equal(expected_cells, cells.xs(method, level="method").rows.sort_index())
    grouped = cells.groupby(["group", "method"])[metrics].mean().unstack("method")
    grouped.columns = [f"test_{method}_{metric}" for metric, method in grouped.columns]
    pd.testing.assert_frame_equal(grouped, published.loc[:, grouped.columns].sort_index(), rtol=0, atol=1e-8)
    grouped.to_csv(output / "zhao_test.csv")


def write_article_tables(output):
    """Use the same protocol selection, comparability flags and weights as the README."""
    recalculated = {
        "Peng · online": pd.read_csv(output / "peng/comparison.csv"),
        "Zhao PGKAN · online": pd.read_csv(output / "zhao_test.csv"),
    }
    tables, summaries = [], []
    for protocol, (frame, recipes) in report_protocols().items():
        if protocol in recalculated:
            scores = recalculated[protocol].set_index("group", verify_integrity=True).loc[frame.group]
            columns = {"our_rmse": "test_selected_rmse_pp", "our_mape": "test_selected_mape_pct"}
            if protocol == "Peng · online":
                columns.update(our_val_rmse="val_selected_rmse_pp", our_val_mape="val_selected_mape_pct")
            for dest, source in columns.items():
                fresh = scores[source].set_axis(frame.index)
                pd.testing.assert_series_equal(frame[dest], fresh, check_names=False, rtol=0, atol=2e-6)
                frame[dest] = fresh
        summary = published_table.summary(frame, overall_scores(frame))
        summary["protocol"], summary["groups"] = protocol, len(frame)
        summary["validation_rows"] = frame.validation_rows.sum()
        summaries.append(summary)
        origin = "recomputed_from_cell_scores" if protocol in recalculated else "released_protocol_metrics"
        ensemble = frame.group.map(recipes).str.replace("`", "", regex=False).str.replace("<br>", " | ", regex=False)
        frame = frame.assign(protocol=protocol, ensemble=ensemble, ensemble_test_source=origin)
        if frame.ensemble.isna().any():
            raise ValueError(f"{protocol}: missing ensemble recipe")
        tables.append(frame)
    table = pd.concat(tables, ignore_index=True)
    metrics = ["validation_rows", "paper_val_rmse_pp", "paper_val_mape_pct", "paper_rmse_pp", "paper_mape_pct",
               "comparable_rmse", "comparable_mape", "single_val_rmse", "single_val_mape", "single_rmse", "single_mape",
               "our_val_rmse", "our_val_mape", "our_rmse", "our_mape", "author_val_rmse", "author_val_mape",
               "author_rmse", "author_mape"]
    columns = ["protocol", "group", "single_model", "ensemble", "paper_model", "author_model",
               *metrics, "ensemble_test_source", "scope", "source"]
    table[columns].set_index(["protocol", "group"], verify_integrity=True).to_csv(output / "article_metrics.csv")
    pd.DataFrame(summaries)[["protocol", "groups", *metrics]].to_csv(output / "article_summary.csv", index=False)
    return len(tables), len(table)
