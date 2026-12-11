"""Render or verify the SoH comparisons in the README from the released result tables."""

import argparse
import json

import numpy as np
import pandas as pd

from soh.constants import PROJECT_ROOT, PROCESSED_RESULTS
from recharge.protocols import (
    REPORT_SECTIONS, overall_scores, released_protocols, report_protocols, selected_zhao,
)
from soh.release.xjtu_readme import update_block, update_xjtu_readmes
from soh.yohannes.chemistry_data import FOLDERS as YOHANNES_DATASETS
from results_analysis_code.article_tables import number, peng_cohort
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
        headings.append("Статья (валидация)")
    headings.extend(["Статья (тест)", "Ансамбль (валидация)", "Ансамбль (тест)",
                     "Одиночная модель (валидация)", "Одиночная модель (тест)"])
    alignment = "|---|" + "---:|" * (len(headings) - 1)
    if recipes is not None:
        if len(recipes) != len(rows):
            raise ValueError("Expected one ensemble description per row")
        headings.append("Состав ансамбля и веса")
        alignment += "---|"
    lines = ["| " + " | ".join(headings) + " |", alignment]
    for i, (label, (paper, ensemble, single)) in enumerate(rows):
        values = [label, *(paper if show_paper_val else paper[1:]), *ensemble, *single]
        if recipes is not None:
            values.append(recipes[i])
        lines.append("| " + " | ".join(value.replace("|", r"\|") for value in values) + " |")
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
            single_test += f"<br>Фильтр `{row.single_filter}`"
        single = (single[0], single_test)
        rows.append((f"**{label}**", (paper, blend, single)))
    means = publication.summary(data, overall_scores(data))
    rows.append(("**Итого**", article_cells(means, ensemble, "single")))
    source = publication.sources(data)
    if collapsible:
        table = score_table("Группа", rows, recipes=[*recipes, "—"])
        return folded(f"Метрики и составы ансамблей по группам ({len(data)})", [source, "", *table])
    return [source, "", *score_table("Группа", rows)]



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

    lines = []
    for mode, comparisons in REPORT_SECTIONS.items():
        lines.extend([f"### {mode}", ""])
        if mode == "Online":
            lines.append("Модель использует измерения, доступные к моменту прогноза. Параметры нормировки определяем по обучающим батареям.")
        else:
            lines.append("Для ретроспективной оценки доступна полная запись тестовой батареи, включая будущие циклы.")
        rows = []
        recipe_links = []
        validation_counts = {}
        wins_by_study = []
        for name, label in comparisons:
            groups, _ = current[name]
            total = publication.summary(groups, overall_scores(groups))
            wins = publication.wins(groups, "our")
            validation_counts.setdefault(int(groups.validation_rows.sum()), []).append(label)
            rows.append((f"**{label}**", article_cells(total, "our", "single")))
            recipe_links.append(f"[По группам ({len(groups)})](#{GROUP_ANCHORS[name]})")
            if wins != "—":
                wins_by_study.append(f"{label.split(' · ')[0]} — {wins.replace(' · обе', ' по обеим метрикам').replace(' · RMSE', ' по RMSE')}")
        table = score_table("Протокол", rows, recipes=recipe_links)
        lines.extend(["", *folded(f"Сводная таблица {mode.lower()}", table), ""])
        counts = [f"{', '.join(names)} — " + f"{count:,}".replace(",", " ")
                  for count, names in validation_counts.items()]
        lines.append("**Число циклов на валидации.** " + ". ".join(counts) + ".")
        if wins_by_study:
            lines.extend(["", "**Группы, где тестовая ошибка ансамбля ниже опубликованной.** " + ", ".join(wins_by_study) + "."])
        lines.append("")
        if mode == "Online":
            lines.extend([f"В тесте Peng {peng_cycles} циклов. В таблице 10 автор приводит только RMSE. Для общей строки ReCharge усредняет минимальные значения RMSE из этой таблицы по 11 группам. [Таблица 10 Peng](https://www.mdpi.com/1996-1073/19/20/4805#energies-19-04805-t010)", ""])
        else:
            lines.extend(["У Wang десять сопоставимых групп. Оценка ретроспективная: на выбор части конфигураций ReCharge повлиял тест. Авторская MAPE использует прогноз в знаменателе, ошибки усредняются по сегментам. На MIT таблица 2 и приложение S6 расходятся. У Yohannes взято среднее ошибок десяти запусков из таблицы S4. [Условия отбора](#условия-сравнения) · [Таблица 2 Wang](https://www.nature.com/articles/s41467-024-48779-z/tables/2) · [Приложение Yohannes](https://ars.els-cdn.com/content/image/1-s2.0-S2666546826002545-mmc1.docx)", ""])

    lines.extend(["## Как авторы выбирали модели", "",
                  "В каждой строке указаны правило отбора и группы, к которым оно относится. Валидационные ошибки в таблицах ниже рассчитаны в ReCharge. "
                  "Для Peng в столбце «Статья (тест)» указана конфигурация с наименьшей опубликованной RMSE в каждой группе.", ""])
    selection_rows = ["| Статья и датасеты | Как выбирали модель или эпоху | Что означает результат на тесте |",
                      "|---|---|---|"]
    for author, note in SELECTION.items():
        sources = " · ".join(f"[{title}]({url})" for title, url in note.sources.items())
        selection_rows.append(f"| **{author} · {note.model}**<br>{note.datasets} | {note.selection} | {note.comparison} {sources} |")
    lines.extend([*folded("Правила отбора по пяти статьям и всем датасетам", selection_rows), ""])
    lines.extend(["## Метрики и ансамбли по датасетам", "", f'<a id="{GROUP_ANCHORS["Peng · online"]}"></a>', "",
                  "### Bo Peng · Deployable Self-Referenced Features · online", "",
                  "Peng выделил минимальную тестовую RMSE среди восьми конфигураций в каждой группе. В ReCharge сравнивали от 39 до 42 одиночных моделей на группу. Выбирали модель с наименьшей RMSE по всем валидационным циклам группы, при равной RMSE — с наименьшей MAPE. На тесте сначала усредняли ошибки батарей внутри группы с равным весом, затем брали медиану пяти запусков. [Проверенные кандидаты](processed_results/selections/article_singles.csv) · [Как авторы выбирали модели](#как-авторы-выбирали-модели)", ""])
    groups, recipes = current["Peng · online"]
    lines.extend(dataset_table(groups, recipes, collapsible=True))
    lines.extend(["", "Базовые веса ансамбля из пяти или менее моделей подбирали на трёх валидационных разбиениях по батареям. В протоколе Peng дополнительно проверили условные веса и фильтр, который использует историю до текущего цикла. В столбце состава сначала указаны веса базовых моделей, затем поправка, если её применяли. [Базовые веса](processed_results/peng_cnn_blend/plans.json) · [Выбор по валидации](processed_results/peng_online_selection/README.md#как-выбирали-модели) · [Итоговые параметры](processed_results/peng_online_selection/plans.json)", "",
                  "### Когда можно оценить SoH в режиме online", "",
                  "У Peng, Liu, Wang и Zhao для оценки текущего цикла нужны признаки его зарядки. В опытах Yohannes до заряда используем семь признаков последней завершённой зарядки и историю до неё. После заряда доступны признаки текущей зарядки. Этот режим также охватывает первую запись батареи. [Признаки и разбиения Yohannes](processed_results/yohannes_chemistries/README.md#когда-можно-дать-прогноз)", "",
                  "### Другие исследования", "",
                  f"В online-сравнении по протоколам Liu и Wang использованы одни и те же тестовые циклы ({matched_cycles}). Для каждого протокола указаны ошибки на валидации и тесте и состав ансамбля. [Условия сравнения](BENCHMARKS.md#что-совпадает-с-протоколами-статей) · [Источники опубликованных чисел](processed_results/selections/published_article_metrics.csv)"])
    for mode, comparisons in REPORT_SECTIONS.items():
        for name, label in comparisons:
            if name == "Peng · online":
                continue
            lines.extend(["", f'<a id="{GROUP_ANCHORS[name]}"></a>', "", f"#### {mode} · {label}", ""])
            groups, recipes = current[name]
            if name == "Zhao PGKAN · online" and (PROCESSED_RESULTS / "pgkan_age_residual").is_dir():
                lines.extend(["В XJTU и TJU вес прогноза Ridge с поправкой HistGB составил 20%, в MIT и HUST — 0%. "
                              "Ridge оценивает возрастной тренд, а HistGB предсказывает поправку по признакам зарядки. Вес их общего прогноза подбирали на валидации. "
                              "[Сравнение с предыдущим ансамблем и отдельным кандидатом](processed_results/pgkan_age_residual/README.md)", ""])
            lines.extend(dataset_table(groups, recipes, yohannes=name.startswith("Yohannes"), collapsible=True))
    overview = "\n".join(lines).strip()
    lines = []
    lines += ["", "### Что совпадает с протоколами статей", "",
              "| Сравнение | Что совпадает | Что учитывать при чтении метрик |",
              "|---|---|---|",
              f"| Peng, таблица 10 (online) | {len(peng)} групп, {peng.test_cells.sum()} тестовые батареи и {peng_cycles} циклов. В Pipeline B границы нормировки берутся с обучающих батарей, индекс сохранённой записи делится на 200. | Ошибку сначала считают по каждой батарее, затем усредняют по группе и берут медиану пяти запусков. Статья публикует RMSE. Локальный повтор позволяет проверить также MAPE на тех же батареях. [Таблица 10](https://www.mdpi.com/1996-1073/19/20/4805#energies-19-04805-t010) · [Локальный повтор](processed_results/full_suite/peng_article_refit.csv) |",
              f"| Liu PIKAN и Wang PINN4SOH, online | У каждого автора совпали списки батарей разработки и теста во всех {len(shared)} группах. Ошибки обеих сторон пересчитаны на {matched_cycles} общих циклах с проверкой меток SoH. | Авторские сети переобучены с seed 42 и исходной обработкой полной записи. ReCharge использует доступную к моменту оценки историю. Разница в ошибке отражает и выбор модели, и доступ к данным. [Сверка батарей, циклов и меток](processed_results/full_suite/online_authors.csv) |",
              "| Опубликованный чекпойнт Liu, online | Прогнозы отдельно сопоставлены с сохранённым чекпойнтом Liu по ключу «батарея, цикл» и значению SoH. | Чекпойнт используется для дополнительной локальной сверки. Колонка «Статья» берёт числа только из опубликованного источника, указанного при этом протоколе. [Сверка с чекпойнтом](processed_results/full_suite/matched_liu_checkpoint.csv) · [Источники таблиц](processed_results/selections/published_article_metrics.csv) |",
              "| Zhao PGKAN | ReCharge и локальный повтор PGKAN проверены на четырёх разбиениях открытого кода. Батчи XJTU и TJU объединены внутри каждого набора. | Для TJU код даёт 104 батареи разработки и 26 тестовых, приложение статьи — 105 и 25. В третьем батче код откладывает две батареи, приложение указывает одну. [Приложение, таблица I](https://ars.els-cdn.com/content/image/1-s2.0-S2352152X26044324-mmc1.pdf) · [Батареи и циклы повтора](processed_results/author_refit/pgkan_online.csv) |",
              "| Yohannes IAW-PI-EKAN | В итоговом offline-сравнении тестовые метки совпали с архивом на восьми наборах. | В публикации усредняются ошибки десяти сетей. Ошибку усреднённого прогноза и результат онлайн-обработки до или после заряда проверили отдельно. [Сверка с архивом](processed_results/yohannes_chemistries/matched_offline.csv) · [Online-повтор](processed_results/online_neural_blends/comparisons.csv) |",
              "", f"**Пример XJTU-2C (XJTU B1).** На тех же двух тестовых ячейках Peng оценивает {example.online_rows} циклов. После сопоставления с Liu остаётся {example.shared_rows} общих циклов. У выбранных для каждого протокола моделей ReCharge RMSE составляет {number(current['Peng · online'][0].set_index('group').at['XJTU-2C', 'our_rmse'])} п.п. на первом наборе строк и {number(current['Liu PIKAN · online'][0].set_index('group').at['XJTU_B1', 'our_rmse'])} п.п. на втором. Внутри каждой пары обе стороны оценены на одних строках. [Результаты Peng](README.md#peng-online) · [Результаты Liu](processed_results/online_neural_blends/comparisons.csv)",
              "", "У Wang ошибки в статье приведены в таблице 2. Для отдельной проверки также подсчитано среднее ошибок десяти архивных запусков. [Таблица 2 Wang](https://www.nature.com/articles/s41467-024-48779-z/tables/2) · [Проверка по чекпойнтам](processed_results/author_refit/wang_archive.csv)"]
    lines += ["", "В таблицах указаны RMSE в п.п. SoH, MAPE в процентах и веса ансамбля для каждой группы. Прочерк означает, что для этой выборки нет подтверждённого значения. При подсчёте групп с меньшей ошибкой учитываются только сопоставимые результаты.",
              "", "В offline-протоколе Wang запись делят на сегменты по скачкам SoH. В знаменателе MAPE используют прогноз. Для MIT таблица 2 расходится с приложением S6 и архивом авторов, поэтому результат приведён для справки. В протоколе Yohannes до начала зарядки доступны циклы по t−1 включительно, после зарядки — и текущий цикл t. [Конфигурации и метрики валидации](processed_results/online_neural_blends/capacity_curves.csv) · [Сверка с таблицей Wang](processed_results/selections/wang_paper_scoring.csv)"]
    lines += ["", "[Как авторы выбирали модели и эпохи для каждого датасета](README.md#как-авторы-выбирали-модели)"]
    return overview, "\n".join(lines).strip()


def battery_applications():
    catalog = json.loads((PROJECT_ROOT / "results_analysis_code/battery_applications.json").read_bytes())
    lines = [catalog["lead"]]
    for i, section in enumerate(catalog["sections"]):
        lines += ["", "<details open>" if i == 0 else "<details>", f"<summary>{section['title']}</summary>", "",
                  "| Датасет | Ячейка | Где используется | Применимость к кикшерингу | Источники |",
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
