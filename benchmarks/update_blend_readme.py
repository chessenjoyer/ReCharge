"""Render or verify the SoH comparisons in the README from the released result tables."""

import argparse
import json

import numpy as np
import pandas as pd

from soh.constants import MAX_ENSEMBLE_MODELS, PROJECT_ROOT, PROCESSED_RESULTS
from soh.peng.ensemble import component_count
from soh.yohannes.chemistry_data import FOLDERS as YOHANNES_DATASETS
from results_analysis_code.article_tables import article_blends, article_tables, blend_text, number, peng_cohort, summary_rows
from results_analysis_code.benchmark_history import format_history
from results_analysis_code.xjtu_2c_report import SELECTION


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


def dataset_table(data, blends, *, yohannes=False):
    """Render the paired test scores and the recipe that produced each prediction."""
    lines = [
        "| Датасет / группа | Модель авторов | RMSE авторов | RMSE ReCharge | MAPE авторов | MAPE ReCharge | Итоговый ансамбль ReCharge |",
        "|---|---|---:|---:|---:|---:|---|",
    ]

    def metrics(row):
        cells = []
        for metric in ("rmse", "mape"):
            pair = [f"{row[side + '_' + metric]:.4f}".replace(".", ",") for side in ("author", "our")]
            cells.extend(mark_lowest(*pair))
        return " | ".join(cells)

    for _, row in data.iterrows():
        group = row["group"]
        label = YOHANNES_DATASETS[group] if yohannes else group
        lines.append(f"| {label} | {row.author_model} | {metrics(row)} | {blends[group]} |")
    lines.append(f"| **Среднее по группам** | — | {metrics(data.mean(numeric_only=True))} | — |")
    return lines


def peng_cnn_table(reference):
    folder = PROCESSED_RESULTS / "peng_cnn_blend"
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
    lines = ["| Группа | Модель Peng | Peng, повтор | Исходный ансамбль | После добавления CNN в подбор | Выбранные модели и веса |",
             "|---|---|---:|---:|---:|---|"]

    def row_scores(row):
        pairs = [f"{row[p + '_rmse_pp']:.4f} / {row[p + '_mape_pct']:.4f}".replace(".", ",")
                 for p in ("peng", "current", "selected")]
        return " | ".join(mark_lowest(*pairs))

    for group, row in data.iterrows():
        plan = plans[group]["selected"]
        weights = plan["weights"]
        count = component_count(weights)
        if count != plan["model_count"] or not 1 <= count <= MAX_ENSEMBLE_MODELS:
            raise ValueError(f"Incorrect number of model heads for {group}")
        recipe = blend_text(weights)
        processing = plan["postprocessing"]
        if processing.get("holt_span", 1) > 1:
            recipe += f"<br>Холт ({processing['holt_span']})"
        if lag := processing.get("lag_correction"):
            direction = ", только при снижении" if lag["downward_only"] else ""
            recipe += f"<br>EMA с поправкой на запаздывание ({lag['span']}{direction})"
        if processing.get("damage_filter"):
            recipe += "<br>Фильтр износа и восстановления"
        if plan["kind"] == "incumbent":
            recipe += "<br>Сохранён исходный ансамбль"
        lines.append(f"| {group} | {row.paper_model} | {row_scores(row)} | {recipe} |")
    means = data.mean(numeric_only=True)
    lines.append(f"| **Среднее по 11 группам** | — | {row_scores(means)} | — |")
    wins = ((data.selected_rmse_pp < data.peng_rmse_pp) & (data.selected_mape_pct < data.peng_mape_pct)).sum()
    peng, selected = mark_lowest(f"{number(means.peng_rmse_pp)} / {number(means.peng_mape_pct)}",
                                 f"{number(means.selected_rmse_pp)} / {number(means.selected_mape_pct)}")
    overview = f"| Bo Peng · GBDT / TabPFN · после добавления CNN в подбор | {peng} | {selected} | {wins}/{len(data)} |"
    return lines, overview


def online_timing(tables):
    before = tables["Yohannes · online · до заряда"].set_index("group", verify_integrity=True)
    after = tables["Yohannes · online · после заряда"].set_index("group", verify_integrity=True)
    if set(before.index) != set(after.index) or set(before.index) != set(YOHANNES_DATASETS):
        raise ValueError("Different Yohannes datasets before and after charge")
    lines = [
        "### Когда можно оценить SoH в режиме online", "",
        "| Протокол ReCharge | Датасеты | До начала зарядки текущего цикла | С данными зарядки текущего цикла |",
        "|---|---|---|---|",
        "| Bo Peng · Deployable Self-Referenced Features | XJTU (6 режимов), TJU (3), HUST, MIT | Не оценивали | 16 признаков зарядного участка текущего цикла и доступная история. |",
        "| Lei Liu · PIKAN и Fujin Wang · PINN4SOH | XJTU B1–B6, TJU B1–B3, HUST, MIT | Не оценивали | Признаки по текущий цикл включительно. Сравнение на пересечении с тестовыми строками каждого автора. В отдельной сверке с архивом Liu доступен тот же момент оценки. |",
        "| Hongwei Zhao · PGKAN | XJTU, TJU, MIT, HUST | Не оценивали | Текущие зарядные признаки и история той же батареи на разбиении Zhao. |",
        "| Zekariyas Yohannes · IAW-PI-EKAN | 8 наборов в таблице ниже | Признаки предыдущей завершённой зарядки и доступная история. Первая оценка относится ко второй записи. | Признаки текущей завершённой зарядки. Оцениваются все записи, включая первую. |", "",
        "**Yohannes на восьми наборах.** В каждой ячейке указаны RMSE в п.п. SoH / MAPE в процентах. Ориентир — прогон авторской сети с фиксированными весами для каждого набора. Списки тестовых батарей совпадают. В режиме «после» добавляется первая запись каждой батареи, поэтому разница средних также зависит от состава тестовых строк.", "",
        "| Датасет | IAW-PI-EKAN до заряда | ReCharge до заряда | IAW-PI-EKAN после заряда | ReCharge после заряда |",
        "|---|---:|---:|---:|---:|",
    ]
    for frame in (before, after):
        frame.loc["Среднее по группам", ["author_rmse", "author_mape", "our_rmse", "our_mape"]] = frame.mean(numeric_only=True)
    for group in before.index:
        cells = []
        for frame in (before, after):
            scores = [f"{frame.at[group, side + '_rmse']:.4f} / {frame.at[group, side + '_mape']:.4f}".replace(".", ",")
                      for side in ("author", "our")]
            cells.extend(mark_lowest(*scores))
        lines.append(f"| {YOHANNES_DATASETS.get(group, group)} | " + " | ".join(cells) + " |")
    return lines


def papers_overview():
    tables = article_tables(PROCESSED_RESULTS)
    blends = article_blends(tables, PROCESSED_RESULTS)
    cnn_table, cnn_overview = peng_cnn_table(tables["Peng · online"])
    def scores(row, prefix):
        return number(row[prefix + "_rmse"]) + " / " + number(row[prefix + "_mape"])

    # One comparison per author and input protocol. Archived checkpoints and
    # averaging errors across individual networks are reported in BENCHMARKS.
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
    sections = {
        "Online": [
            ("Peng · online", "Bo Peng · GBDT / TabPFN · исходный ансамбль"),
            ("Liu PIKAN · online", "Liu · PIKAN"),
            ("Wang PINN · online", "Wang · PINN4SOH"),
            ("Zhao PGKAN · online", "Zhao · PGKAN"),
            ("Yohannes · online · до заряда", "Yohannes · IAW-PI-EKAN, до заряда"),
            ("Yohannes · online · после заряда", "Yohannes · IAW-PI-EKAN, после заряда"),
        ],
        "Offline": [
            ("Liu PIKAN · offline", "Lei Liu · PIKAN, минимумы таблицы 7.1"),
            ("Wang PINN · offline", "Wang · PINN4SOH"),
            ("Yohannes · offline · ансамбль", "Yohannes · ансамбль из 10 IAW-PI-EKAN"),
        ],
    }
    summary = {name: (means, wins) for name, means, wins in summary_rows(tables)}
    lines = []
    for mode, comparisons in sections.items():
        lines.extend([f"### {mode}", ""])
        if mode == "Online":
            lines.append("Скейлер использует статистику обучающих батарей. Для каждого прогноза доступна история ячейки к моменту оценки. Состав и веса ансамбля выбирались на валидации.")
        else:
            lines.append("Ретроспективная оценка допускает использование полной записи тестовой батареи. Для Liu ориентиром служит лучший опубликованный результат отдельно по группе и метрике.")
        lines.extend(["", "| Исследование и модель авторов | Ориентир RMSE / MAPE | ReCharge RMSE / MAPE | Обе ошибки ниже |",
                      "|---|---:|---:|---:|"])
        for name, label in comparisons:
            means, wins = summary[name]
            ref, our = mark_lowest(scores(means, "author"), scores(means, "our"))
            lines.append(f"| {label} | {ref} | {our} | {wins} |")
            if name == "Peng · online":
                lines.append(cnn_overview)
        lines.append("")
        if mode == "Online":
            paper_rmse = number(summary["Peng · online"][0].paper_rmse)
            lines.extend([f"В таблице 10 Bo Peng опубликована RMSE (в среднем {paper_rmse} п.п.). Пары RMSE / MAPE для обеих строк Peng получены при повторе авторских моделей на {peng_cycles} тестовых циклах. Число общих циклов в парных сравнениях с Liu и Wang — {matched_cycles}. Публичный тест изучался в ходе разработки. [Deployable Self-Referenced Features for Cross-Cell Battery State-of-Health Estimation: Randomized Pairing Controls and Benchmarking](https://doi.org/10.3390/en19204805)", ""])
            lines.extend(["У Yohannes обе строки оценивают SoH текущего цикла. **До заряда** доступны семь признаков последней завершённой зарядки и история до неё. **После заряда** доступны также признаки текущей зарядки. В семи наборах авторы определили границы участка по количеству А·ч, накопленных к концу этой зарядной сессии. [Как построены входы и метки](processed_results/yohannes_chemistries/README.md#когда-можно-дать-прогноз)", ""])
    lines.extend(["## Метрики и ансамбли по датасетам", "", "### Bo Peng · Deployable Self-Referenced Features · online", "",
                  "Ошибки посчитаны на одних и тех же тестовых ячейках для каждой пары. RMSE указана в п.п. SoH, MAPE — в процентах. Для Peng сначала усредняем ошибки батарей внутри группы, затем берём медиану пяти запусков. Последняя строка даёт всем группам равный вес.", ""])
    lines.extend(["В каждой ячейке с метриками указаны **RMSE / MAPE**. Сравниваем повтор Peng, исходный ансамбль ReCharge и результат нового подбора. В него добавлены CNN–Transformer (`cnn_transformer`) и та же сеть с CBAM (`cnn_cbam_transformer`). Жирным выделена наименьшая из трёх ошибок отдельно для каждой метрики.", ""])
    lines.extend(cnn_table)
    lines.extend(["", "**Как читать веса.** Прогноз смеси — взвешенное среднее. На трёх валидационных фолдах по батареям SLSQP подбирает веса с суммой 100%, минимизируя совместную ошибку RMSE и MAPE. Затем последовательно исключаем лишние модели, пересчитываем веса и уточняем их с шагом 1%. Состав и фильтрацию фиксируем до теста. TabM занимает два места из пяти, а медианная кривая обучающих батарей `age_reference` — одно. [Алгоритм с формулой, правилом выбора и примером](processed_results/peng_cnn_blend/README.md#как-выбираем-модели-и-веса) · [Веса и фильтры](processed_results/peng_cnn_blend/plans.json) · [Составы исходных ансамблей](BENCHMARKS.md#результаты-по-группам)", ""])
    lines.extend(online_timing(tables))
    lines.extend(["",
                  "### Другие исследования", "",
                  "Раскройте нужный протокол, чтобы увидеть сравнение на его тестовых строках и состав ансамбля для каждого набора. [Разбиения и особенности сопоставления](BENCHMARKS.md#что-совпадает-с-протоколами-статей)"])
    for mode, comparisons in sections.items():
        for name, label in comparisons:
            if name == "Peng · online":
                continue
            lines.extend(["", "<details>", f"<summary>{mode} · {label}</summary>", ""])
            lines.extend(dataset_table(tables[name], blends[name], yohannes=name.startswith("Yohannes")))
            lines.extend(["", "</details>"])
    archive = "Liu PIKAN (архив) · online"
    lines.extend(["", "<details>", "<summary>Online · Lei Liu · PIKAN, сравнение с архивными прогнозами</summary>", ""])
    lines.extend(dataset_table(tables[archive], blends[archive]))
    lines.extend(["", "</details>"])
    overview = "\n".join(lines).strip()
    lines = []
    lines += ["", "### Что совпадает с протоколами статей", "",
              "| Сравнение | Что совпадает | Что учитывать при чтении метрик |",
              "|---|---|---|",
              f"| Peng, таблица 10 (online) | {len(peng)} групп, {peng.test_cells.sum()} тестовые батареи и {peng_cycles} циклов. В Pipeline B границы нормировки берутся с обучающих батарей, индекс сохранённой записи делится на 200. | Ошибку сначала считают по каждой батарее, затем усредняют по группе и берут медиану пяти запусков. ReCharge подбирает состав ансамбля на валидации. В статье опубликована RMSE. Колонка «Автор RMSE / MAPE» показывает наш повтор победителя таблицы 10. [Статья Peng](https://doi.org/10.3390/en19204805) · [Метрики статьи и повтора](processed_results/full_suite/peng_article_refit.csv) |",
              f"| Liu PIKAN и Wang PINN4SOH, online | У каждого автора совпали списки батарей разработки и теста во всех {len(shared)} группах. Ошибки обеих сторон пересчитаны на {matched_cycles} общих циклах с проверкой меток SoH. | Авторские сети переобучены с seed 42 и исходной обработкой полной записи. ReCharge использует доступную к моменту оценки историю. Разница в ошибке отражает и выбор модели, и доступ к данным. [Сверка батарей, циклов и меток](processed_results/full_suite/online_authors.csv) |",
              "| Liu PIKAN (архив), online | Прогнозы отдельно сопоставлены с сохранённым чекпойнтом Liu по ключу «батарея, цикл» и значению SoH. | Авторская колонка относится к архивным весам. В offline-строке Liu ориентир другой — опубликованный минимум таблицы 7.1 отдельно по каждой метрике. [Сверка с чекпойнтом](processed_results/full_suite/matched_liu_checkpoint.csv) · [Таблица 7.1](processed_results/full_refit/liu.csv) |",
              "| Zhao PGKAN | ReCharge обучен отдельно на четырёх разбиениях Zhao, с теми же тестовыми батареями и номинальной ёмкостью для расчёта SoH. Ошибки пересчитаны на общих циклах. | У Zhao все батчи XJTU образуют одну группу, а батчи TJU — другую. В таблице сравниваются результаты на этих объединённых группах. [Батареи и циклы по четырём разбиениям](processed_results/author_refit/pgkan_online.csv) |",
              "| Yohannes IAW-PI-EKAN | В итоговом offline-сравнении тестовые метки совпали с архивом на восьми наборах. | Для offline отдельно указаны средняя ошибка десяти авторских сетей и ошибка их усреднённого прогноза. Для online ориентир — локальный повтор IAW-PI-EKAN на доступных входах до или после текущего заряда. [Сверка с архивом](processed_results/yohannes_chemistries/matched_offline.csv) · [Online-повтор](processed_results/online_neural_blends/comparisons.csv) |",
              "", f"**Пример XJTU-2C (XJTU B1).** На тех же двух тестовых ячейках Peng оценивает {example.online_rows} циклов. После сопоставления с Liu остаётся {example.shared_rows} общих циклов. У выбранных для каждого протокола моделей ReCharge RMSE составляет {number(tables['Peng · online'].set_index('group').at['XJTU-2C', 'our_rmse'])} п.п. на первом наборе строк и {number(tables['Liu PIKAN · online'].set_index('group').at['XJTU_B1', 'our_rmse'])} п.п. на втором. Внутри каждой пары обе стороны оценены на одних строках. [Результаты Peng](processed_results/peng_online_refinement/comparison.csv) · [Результаты Liu](processed_results/online_neural_blends/comparisons.csv)",
              "", "В offline-сравнении с Wang в качестве ориентира используется среднее ошибок десяти архивных запусков. [Метрики Wang](processed_results/author_refit/wang_archive.csv)"]
    lines += ["", "Веса ансамблей показаны отдельно для каждой группы. У Yohannes до заряда доступны циклы до t−1, после заряда доступен и текущий цикл t. [Конфигурации и метрики валидации](processed_results/online_neural_blends/capacity_curves.csv)"]
    lines += ["", "<details>", "<summary>Как в статьях выбирали модели и эпохи</summary>", ""]
    for study, method, url in SELECTION:
        lines.append(f"- **{study}.** {method} [Источник]({url})")
    lines += ["", "</details>"]
    for name, data in tables.items():
        peng = "paper_rmse" in data
        lines += ["", "<details>", f"<summary>{name} — результаты по группам</summary>", "",
                  "| Группа | Модель авторов | " + ("Статья RMSE | " if peng else "") + "Автор RMSE / MAPE | ReCharge RMSE / MAPE | Состав ReCharge для этой группы |",
                  "|---|---|" + ("---:|" if peng else "") + "---:|---:|---|"]
        for _, row in data.iterrows():
            cells = [number(row.paper_rmse)] if peng else []
            metrics = " | ".join(mark_lowest(*cells, scores(row, "author"), scores(row, "our")))
            lines.append(f"| {row['group']} | {row.author_model} | {metrics} | {blends[name][row['group']]} |")
        lines += ["", "</details>"]
    lines += ["", "Вес компонента округлён до сотых процента. В названиях `raw` означает признаки текущего заряда, `history` — использование истории, `trend` — признаки тренда. У TabM указан общий вес двух голов. Две offline-строки Yohannes используют одну смесь ReCharge и разные авторские ориентиры. [Веса и обработка прогноза Peng](processed_results/peng_physics_final/plans.json) · [Параметры итогового фильтра](processed_results/peng_damage_filter/plans.json) · [Веса остальных online-ансамблей](processed_results/online_neural_blends/comparisons.csv) · [Компоненты Yohannes offline](processed_results/yohannes_chemistries/matched_offline.csv) · [Модели offline на разбиениях Liu](processed_results/full_history/README.md#состав-моделей-в-readme)"]
    return overview, "\n".join(lines).strip()


def update_block(path, marker, body, check):
    text = path.read_text(encoding="utf8")
    start, end = f"<!-- {marker}:start -->", f"<!-- {marker}:end -->"
    before, rest = text.split(start)
    existing, after = rest.split(end)
    block = "\n\n" + body + "\n\n"
    if check:
        if existing != block:
            raise ValueError("The README comparison differs from the released metrics")
    else:
        path.write_text(before + start + block + end + after, encoding="utf8", newline="\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    base = peng_cohort()
    overview, groups = papers_overview()
    update_block(PROJECT_ROOT / "README.md", "article-comparison", overview, args.check)
    update_block(PROJECT_ROOT / "BENCHMARKS.md", "article-groups", groups, args.check)
    update_block(PROJECT_ROOT / "BENCHMARKS.md", "full-suite", format_history(base), args.check)


if __name__ == "__main__":
    main()
