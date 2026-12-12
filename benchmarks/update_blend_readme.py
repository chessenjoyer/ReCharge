"""Render or verify the SoH comparisons in the README from the released result tables."""

import argparse
import json

import numpy as np
import pandas as pd

from soh.constants import PROJECT_ROOT, PROCESSED_RESULTS
from recharge.protocols import (
    REPORT_SECTIONS, overall_scores, released_protocols, report_protocols, selected_zhao,
)
from soh.release.summary import english_label
from soh.release.xjtu_readme import update_block, update_xjtu_readmes
from soh.yohannes.chemistry_data import FOLDERS as YOHANNES_DATASETS
from results_analysis_code.article_tables import peng_cohort
from results_analysis_code import published_table as publication
from results_analysis_code.paper_selection import SELECTION


GROUP_ANCHORS = {
    "Peng · online": "peng-online",
    "Liu PIKAN · online": "liu-online",
    "Wang PINN · online": "wang-online",
    "Zhao PGKAN · online": "zhao-online",
    "Yohannes · online · до заряда": "yohannes-online-before-charge",
    "Yohannes · online · после заряда": "yohannes-online-after-charge",
    "Liu PIKAN · offline": "liu-offline",
    "Wang PINN · offline": "wang-offline",
    "Yohannes · offline · среднее ошибок": "yohannes-offline",
}


def mark_lowest(*cells):
    """Compare displayed RMSE and MAPE separately; a lone RMSE has no MAPE."""
    parts = [cell.split(" / ") for cell in cells]
    for i in range(max(map(len, parts), default=0)):
        values = {j: float(row[i].replace(",", ".")) for j, row in enumerate(parts) if i < len(row)}
        if len(set(values.values())) > 1:
            best = min(values.values())
            for j, value in values.items():
                if value == best:
                    parts[j][i] = f"**{parts[j][i]}**"
    return [" / ".join(row) for row in parts]


def validation_cells(row, methods):
    """Rank the locally evaluated models on the same validation split."""
    pairs = {}
    for method in methods:
        scores = [row.get(f"{method}_val_{metric}", np.nan) for metric in ("rmse", "mape")]
        if np.isfinite(scores).all():
            pairs[method] = " / ".join(publication.decimal(v, 4) for v in scores)
        elif any(np.isfinite(scores)):
            raise ValueError(f"Incomplete RMSE / MAPE pair for {method}")
    ranked = dict(zip(pairs, mark_lowest(*pairs.values()), strict=True))
    return [ranked.get(method, "—") for method in methods]



def article_cells(row, *methods):
    """Return one (validation, test) pair per column group, starting with the paper."""
    test = publication.tests(row, methods)
    for method in methods:
        scores = [row.get(f"{method}_{metric}", np.nan) for metric in ("rmse", "mape")]
        if any(np.isfinite(scores)) and not np.isfinite(scores).all():
            raise ValueError(f"Incomplete RMSE / MAPE pair for {method}")
    published_val = [row.get(k, np.nan) for k in ("paper_val_rmse_pp", "paper_val_mape_pct")]
    val = (" / ".join(publication.decimal(v, 4) if pd.notna(v) else "—" for v in published_val)
           if any(pd.notna(v) for v in published_val) else "—")
    return [(val, test[0]), *zip(validation_cells(row, methods), test[1:], strict=True)]



def score_table(first_column, rows, *, recipes=None):
    """The paper gets a validation column only when a source provides that result."""
    show_paper_val = any(paper[0] != "—" for _, (paper, _, _) in rows)
    headings = [first_column]
    if show_paper_val:
        headings.append("Paper (validation)")
    headings.extend(["Paper (test)", "Ensemble (validation)", "Ensemble (test)",
                     "Single model (validation)", "Single model (test)"])
    alignment = "|---|" + "---:|" * (len(headings) - 1)
    if recipes is not None:
        if len(recipes) != len(rows):
            raise ValueError("Expected one ensemble description per row")
        headings.append("Ensemble members and weights")
        alignment += "---|"
    lines = ["| " + " | ".join(headings) + " |", alignment]
    for i, (label, (paper, ensemble, single)) in enumerate(rows):
        values = [label, *(paper if show_paper_val else paper[1:]), *ensemble, *single]
        if recipes is not None:
            values.append(recipes[i])
        lines.append("| " + " | ".join(english_label(value).replace("|", r"\|") for value in values) + " |")
    return lines


def folded(title, content):
    return ["<details>", f"<summary>{title}</summary>", "", *content, "", "</details>"]


def dataset_table(data, blends, *, yohannes=False, ensemble="our", collapsible=False):
    """Keep the main README's recipes in a separate column and the archive layout intact."""
    rows = []
    recipes = []
    for _, row in data.iterrows():
        group = row["group"]
        label = YOHANNES_DATASETS[group] if yohannes else group
        paper, blend, single = article_cells(row, ensemble, "single")
        if pd.notna(row.paper_model):
            paper = (paper[0], f"{paper[1]}<br>{row.paper_model}")
        recipe = blends[group].replace("% + ", "%<br>")
        if collapsible:
            recipes.append(recipe)
        else:
            blend = (blend[0], f"{blend[1]}<br>{recipe}")
        single_test = f"{single[1]}<br>`{row.single_model}`"
        if pd.notna(row.single_filter) and row.single_filter != "none":
            single_test += f"<br>Filter `{row.single_filter}`"
        single = (single[0], single_test)
        rows.append((f"**{label}**", (paper, blend, single)))
    means = publication.summary(data, overall_scores(data))
    rows.append(("**Overall**", article_cells(means, ensemble, "single")))
    source = publication.sources(data)
    if collapsible:
        table = score_table("Group", rows, recipes=[*recipes, "—"])
        return folded(f"Scores and ensemble weights by group ({len(data)})", [source, "", *table])
    return [source, "", *score_table("Group", rows)]



def papers_overview():
    current = report_protocols()
    peng = peng_cohort()
    audit = pd.read_csv(PROCESSED_RESULTS / "full_suite/online_authors.csv")
    paired = audit[audit.author.isin(["liu", "wang"])]
    if not paired[["scored", "same_development_cells", "same_test_cells"]].all().all() or paired.target_mismatches.any():
        raise ValueError("Recheck the README description of matched Liu and Wang splits")
    shared = paired.pivot(index="online_unit", columns="author", values="shared_rows")
    if set(shared.index) != set(peng.index) or not shared.liu.equals(shared.wang):
        raise ValueError("Liu and Wang comparison groups or matched row counts differ")
    example = paired.set_index(["author", "group"]).loc["liu", "XJTU_B1"]
    peng_cycles = f"{peng.cycles.sum():,}".replace(",", " ")
    matched_cycles = f"{shared.liu.sum():,}".replace(",", " ")

    lines = ["Scores are **RMSE (SoH percentage points) / MAPE (%)**. Lower is better. A dash means no verified score. "
             "Bold values mark the lowest comparable error for each metric at the published precision.", ""]
    for mode, comparisons in REPORT_SECTIONS.items():
        lines.extend([f"### {mode}", ""])
        if mode == "Online":
            lines.append("Each prediction uses only measurements available by that cycle. Scaling parameters come from training cells.")
        else:
            lines.append("This retrospective protocol uses the complete test-cell record, including future cycles.")
        rows = []
        recipe_links = []
        validation_counts = {}
        wins_by_study = []
        for name, label in comparisons:
            label = english_label(label)
            groups, _ = current[name]
            total = publication.summary(groups, overall_scores(groups))
            wins = publication.wins(groups, "our")
            validation_counts.setdefault(int(groups.validation_rows.sum()), []).append(label)
            rows.append((f"**{label}**", article_cells(total, "our", "single")))
            recipe_links.append(f"[Groups ({len(groups)})](#{GROUP_ANCHORS[name]})")
            if wins != "—":
                wins_by_study.append(f"{label.split(' · ')[0]} — {wins}")
        table = score_table("Protocol", rows, recipes=recipe_links)
        lines.extend(["", *folded(f"{mode} summary", table), ""])
        counts = [f"{', '.join(names)} — " + f"{count:,}".replace(",", " ")
                  for count, names in validation_counts.items()]
        lines.append("**Validation cycles.** " + ". ".join(counts) + ".")
        if wins_by_study:
            lines.extend(["", "**Groups where the ensemble lowers the published test error.** " + ", ".join(wins_by_study) + "."])
        lines.append("")
        if mode == "Online":
            lines.extend(["", f"Peng evaluates {peng_cycles} cycles. [Table 10](https://www.mdpi.com/1996-1073/19/20/4805#energies-19-04805-t010) "
                          "reports RMSE only. ReCharge computes the mean of the eleven group minima.", ""])
        else:
            lines.extend(["", "Test results influenced some offline configuration choices. For Wang, the authors' scorer "
                          "averages segment errors and uses predictions in the MAPE denominator. Ten groups are comparable. "
                          "MIT differs between [Table 2](https://www.nature.com/articles/s41467-024-48779-z/tables/2) and Table S6. "
                          "Yohannes reports the mean error of ten runs in "
                          "[Table S4](https://ars.els-cdn.com/content/image/1-s2.0-S2666546826002545-mmc1.docx).", ""])

    lines.extend(["## How the papers selected models", "",
                  "ReCharge calculated the local validation errors. The Peng paper column shows the configuration "
                  "with the lowest published test RMSE in each group.", ""])
    selection_rows = ["| Study and datasets | Model or epoch selection | Interpretation of test scores |",
                      "|---|---|---|"]
    for author, note in SELECTION.items():
        sources = " · ".join(f"[{title}]({url})" for title, url in note.sources.items())
        selection_rows.append(f"| **{author} · {note.model}**<br>{note.datasets} | {note.selection} | {note.comparison} {sources} |")
    lines.extend([*folded("Selection criteria across five studies", selection_rows), ""])
    lines.extend(["## Results and ensembles by dataset", "", f'<a id="{GROUP_ANCHORS["Peng · online"]}"></a>', "",
                  "### Bo Peng · Deployable Self-Referenced Features · online", "",
                  "Peng highlights the lowest test RMSE among eight configurations per group. ReCharge selected from "
                  "39–42 single models per group by the lowest RMSE across pooled validation cycles, breaking ties by MAPE. "
                  "Test errors are equal-weight cell averages followed by the median across five runs. "
                  "[Candidates](processed_results/selections/article_singles.csv) · [Selection rules](#how-the-papers-selected-models)", ""])
    groups, recipes = current["Peng · online"]
    lines.extend(dataset_table(groups, recipes, collapsible=True))
    lines.extend(["", "Three validation splits by cell determine the weights of up to five models. The Peng experiments "
                  "also test conditional weights and a causal filter. Each recipe lists base weights followed by any correction. "
                  "[Base weights](processed_results/peng_cnn_blend/plans.json) · "
                  "[Selection](processed_results/peng_online_selection/README.md) · "
                  "[Final parameters](processed_results/peng_online_selection/plans.json)", "",
                  "### When can the model estimate SoH?", "",
                  "The Peng, Liu, Wang and Zhao protocols use the current charge. Before charging, the Yohannes variant "
                  "uses seven features from the last completed charge and the history up to that point. After charging, "
                  "it uses the current record and can also score the first cycle. "
                  "[Features and splits](processed_results/yohannes_chemistries/README.md)", "",
                  "### Other studies", "",
                  f"The Liu and Wang online comparisons use the same {matched_cycles} test cycles. "
                  "[Protocol alignment](BENCHMARKS.md#protocol-alignment) · "
                  "[Published scores](processed_results/selections/published_article_metrics.csv)"])
    for mode, comparisons in REPORT_SECTIONS.items():
        for name, label in comparisons:
            label = english_label(label)
            if name == "Peng · online":
                continue
            lines.extend(["", f'<a id="{GROUP_ANCHORS[name]}"></a>', "", f"#### {mode} · {label}", ""])
            groups, recipes = current[name]
            if name == "Zhao PGKAN · online" and (PROCESSED_RESULTS / "pgkan_age_residual").is_dir():
                lines.extend(["Ridge fits an age trend and HistGB predicts its residual from charge features. "
                              "Validation gave this combined prediction 20% weight on XJTU and TJU, and zero on MIT and HUST. "
                              "[Ablation](processed_results/pgkan_age_residual/README.md)", ""])
            lines.extend(dataset_table(groups, recipes, yohannes=name.startswith("Yohannes"), collapsible=True))
    overview = "\n".join(lines).strip()
    peng_rmse = current["Peng · online"][0].set_index("group").at["XJTU-2C", "our_rmse"]
    liu_rmse = current["Liu PIKAN · online"][0].set_index("group").at["XJTU_B1", "our_rmse"]
    lines = [
        "### Protocol alignment", "",
        "| Comparison | Shared data or protocol | Interpretation |", "|---|---|---|",
        f"| Peng, online | {len(peng)} groups, {peng.test_cells.sum()} test cells, {peng_cycles} cycles. Pipeline B uses "
        "training-cell scaling and divides the retained record index by 200. | Average across cells, then take the median "
        "of five runs. [Table 10](https://www.mdpi.com/1996-1073/19/20/4805#energies-19-04805-t010) gives RMSE only. "
        "[Our refit](processed_results/full_suite/peng_article_refit.csv) also gives MAPE. |",
        f"| Liu PIKAN and Wang PINN4SOH | All {len(shared)} development and test cell lists agree. Both comparisons "
        f"use {matched_cycles} matched cycles with matching SoH targets. | The original networks were refitted at seed 42 "
        "with full-record preprocessing. ReCharge uses available history. The comparison therefore changes both model "
        "and information access. [Audit](processed_results/full_suite/online_authors.csv) |",
        "| Liu checkpoint | Predictions matched by cell, cycle and SoH. | This [archived checkpoint]"
        "(processed_results/full_suite/matched_liu_checkpoint.csv) is an additional local check. The paper column "
        "uses only [published values](processed_results/selections/published_article_metrics.csv). |",
        "| Zhao PGKAN | The [refit](processed_results/author_refit/pgkan_online.csv) uses four public code splits with "
        "batches pooled within XJTU and TJU. | TJU has 104 development and 26 test cells in code versus 105 and 25 "
        "in [Supplementary Table I](https://ars.els-cdn.com/content/image/1-s2.0-S2352152X26044324-mmc1.pdf). "
        "Batch 3 has two test cells in code and one in the supplement. |",
        "| Yohannes IAW-PI-EKAN | Offline test targets match the [archive]"
        "(processed_results/yohannes_chemistries/matched_offline.csv) on eight datasets. | Table S4 averages ten "
        "individual errors. We score the averaged prediction separately and distinguish [before and after charging]"
        "(processed_results/online_neural_blends/comparisons.csv). |",
        "", f"**XJTU-2C (XJTU B1).** On the same two test cells, Peng scores {example.online_rows} cycles. Matching Liu "
        f"leaves {example.shared_rows} cycles. The corresponding ReCharge models score {peng_rmse:.4f} pp on the first "
        f"set and {liu_rmse:.4f} pp on the second. Both sides within each local comparison use identical rows. "
        "[Peng](README.md#peng-online) · [Liu](processed_results/online_neural_blends/comparisons.csv)",
        "", "Wang's [Table 2](https://www.nature.com/articles/s41467-024-48779-z/tables/2) reports test errors. "
        "We also checked the [mean errors of ten archived runs](processed_results/author_refit/wang_archive.csv). "
        "Wang's offline scorer splits records at SoH jumps and divides absolute errors by predictions for MAPE. "
        "The MIT score is for context because the article and supplement disagree. "
        "[Scoring audit](processed_results/selections/wang_paper_scoring.csv)",
        "", "The before-charge Yohannes variant uses records through cycle t−1. The after-charge variant includes "
        "cycle t. [Validation details](processed_results/online_neural_blends/capacity_curves.csv) · "
        "[Model selection](README.md#how-the-papers-selected-models)",
    ]
    return overview, "\n".join(lines).strip()


def battery_applications():
    catalog = json.loads((PROJECT_ROOT / "results_analysis_code/battery_applications.json").read_bytes())
    lines = [catalog["lead"]]
    for i, section in enumerate(catalog["sections"]):
        lines += ["", "<details open>" if i == 0 else "<details>", f"<summary>{section['title']}</summary>", "",
                  "| Dataset | Cell | Example application | Relevance to shared scooters | Sources |",
                  "|---|---|---|---|---|"]
        for dataset, cell, use, relevance, ids in section["rows"]:
            sources = [catalog["sources"][key] for key in ids]
            links = " · ".join(f"[{s['label']}]({s['url']})" for s in sources)
            lines.append(f"| {dataset} | {cell} | {use} | {relevance} | {links} |")
        if section.get("note"):
            lines += ["", section["note"]]
        lines += ["", "</details>"]
    lines += ["", catalog["takeaway"]]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    update(check=p.parse_args().check)


def update(*, check):
    update_block(PROJECT_ROOT / "README.md", "battery-applications", battery_applications(), check)
    update_xjtu_readmes(PROJECT_ROOT, check=check)
    overview, groups = papers_overview()
    update_block(PROJECT_ROOT / "README.md", "article-comparison", overview, check)
    update_block(PROJECT_ROOT / "BENCHMARKS.md", "article-groups", groups, check)


if __name__ == "__main__":
    main()
