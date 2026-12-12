"""Compare Markdown, notebook and Word tables with their underlying experiments."""

import ast
import csv
import json
import math
import re
from xml.etree import ElementTree
from zipfile import ZipFile

from soh.release.check_common import MODEL_LIMIT, REPO, SCOPES, equal, read_rows, verify
from soh.release.summary import ncm_regime_lines, read_best_observed, table71_lines
from soh.release.xjtu_readme import heldout_rows


def check_presentations(final):
    readme = (REPO / "BENCHMARKS.md").read_text(encoding="utf-8")
    for name, expected in (("benchmark-table", table71_lines()), ("ncm-regime-table", ncm_regime_lines())):
        block = readme.split(f"<!-- {name}:start -->", 1)[1].split(f"<!-- {name}:end -->", 1)[0]
        verify(block.strip().splitlines() == expected, f"README {name} table differs")

    best = read_best_observed()
    for row, base in zip(best, final, strict=True):
        label = row["label"]
        verify(label == base["label"], "Unexpected best-observed cohort order")
        verify(1 <= row["model_count"] <= MODEL_LIMIT, f"{label}: README compact budget exceeded")
        for metric in SCOPES:
            value = row[metric]
            gain = 100 * (1 - value / float(base[f"paper_{metric}"]))
            verify(math.isfinite(value) and value >= 0 and equal(row[f"gain_{metric}"], gain),
                   f"{label}: invalid README {metric} or relative change")
    _check_notebook(best)
    return check_local_links(REPO)


def _check_notebook(best):
    notebook = json.loads((REPO / "Notebooks" / "PIKAN_table_7_1.ipynb").read_text(encoding="utf-8"))
    snapshots = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for stmt in ast.parse("".join(cell["source"])).body:
            if isinstance(stmt, ast.Assign) and any(isinstance(var, ast.Name) and var.id == "best_snapshot"
                                                    for var in stmt.targets):
                snapshots.append(list(csv.DictReader(ast.literal_eval(stmt.value).strip().splitlines())))
    verify(snapshots == [[{key: str(value) for key, value in row.items()} for row in best]],
           "Notebook snapshot differs from the public comparison")


def check_local_links(repo):
    references = 0
    for markdown in repo.rglob("*.md"):
        if any(part.startswith(".") or part in ("artifacts", "build", "dist")
               for part in markdown.relative_to(repo).parts):
            continue
        for target in re.findall(r"\]\(([^)\s]+)\)", markdown.read_text(encoding="utf-8")):
            if target.startswith(("https://", "http://", "mailto:", "#")):
                continue
            path = target.split("#", 1)[0]
            verify((markdown.parent / path).exists(), f"{markdown.relative_to(repo)}: missing {path}")
            references += 1
    return references


def _word_tables(path):
    with ZipFile(path) as doc:
        verify(doc.testzip() is None, f"Damaged Word report: {path.name}")
        root = ElementTree.fromstring(doc.read("word/document.xml"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    tables = {}
    for table in root.findall(".//w:tbl", ns):
        rows = [[" ".join("".join(cell.itertext()).split()) for cell in row.findall("w:tc", ns)]
                for row in table.findall("w:tr", ns)]
        if rows:
            tables.setdefault(rows[0][0], []).append(rows[1:])
    return tables


def check_supervisor_report(path, repo):
    # The archived supervisor tables retain Russian labels and decimal commas.
    def format_number(value, digits=4):
        return f"{value:.{digits}f}".replace(".", ",")

    tables = _word_tables(path)
    expected = []
    for group, cells, cycles, old_rmse, old_mape, new_rmse, new_mape in heldout_rows(repo):
        label = "Среднее" if group == "Mean" else group.removeprefix("XJTU-")
        expected.append([label, str(cells), f"{cycles:,}".replace(",", " "),
                         f"{format_number(old_rmse)} / {format_number(old_mape)}",
                         f"{format_number(new_rmse)} / {format_number(new_mape)}"])
    verify(tables.get("Режим XJTU") == [expected], "Word report: XJTU held-out test table differs from the release")
    experiments = repo / "experiments"

    def metric_pair(row, prefix=""):
        return " / ".join(format_number(float(row[prefix + key])) for key in ["rmse_pp", "mape_pct"])

    wang = {(r["variant"], r["endpoint"]): r for r in read_rows(
        experiments / "xjtu_wang_loss_ablation/results/summary.csv") if r["stage"] == "oof"}
    expected = [[label, metric_pair(wang[v, "wang"]), metric_pair(wang[v, "blend"])]
                for v, label in [("data", "Ошибка по наблюдениям"), ("dynamics", "+ динамика"),
                                 ("direction", "+ направление"), ("both", "+ оба штрафа")]]
    verify(tables.get("Функция потерь") == [expected], "Word report: Wang loss table differs from source")
    control, = (r for r in read_rows(experiments / "xjtu_unseen_regime/results/matched_control_mode.csv")
                if r["group"] == "macro")
    expected = [[label, *[format_number(float(control[prefix + key])) for key in ["rmse_pp", "mape_pct"]]]
                for prefix, label in [("seen_", "Есть другие батареи того же режима"),
                                      ("unseen_", "Режим целиком исключён")]]
    verify(tables.get("Режим оценочной батареи в обучении") == [expected], "Word report: regime transfer table differs from source")
    partial = experiments / "xjtu_partial_charge/results"
    coverage = {r["window"]: r for r in read_rows(partial / "coverage.csv")
                if (r["scope"], r["split"], r["regime"]) == ("common", "test", "ALL")}
    scores = {(r["window"], r["split"]): r for r in read_rows(partial / "metrics.csv")
              if (r["cohort"], r["regime"], r["model"]) == ("common", "ALL", "CatBoost")}
    expected = [[label, format_number(float(coverage[w]["time_median_s"]) / 60, 2),
                 metric_pair(scores[w, "development_oof"], "macro_"), metric_pair(scores[w, "test"], "macro_")]
                for w, label in [("q10", "0,10 А·ч"), ("q25", "0,25 А·ч"), ("q50", "0,50 А·ч"), ("full", "Вся стадия")]]
    verify(tables.get("Принятый заряд") == [expected], "Word report: partial charge table differs from source")
