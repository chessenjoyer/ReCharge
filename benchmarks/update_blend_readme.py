"""Render or verify the SoH comparisons in the README from the released result tables."""

import argparse

import pandas as pd

from soh.constants import PROJECT_ROOT, PROCESSED_RESULTS
from results_analysis_code.article_tables import article_blends, article_tables, number, peng_cohort, summary_rows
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


def papers_overview():
    tables = article_tables(PROCESSED_RESULTS)
    blends = article_blends(tables, PROCESSED_RESULTS)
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
            ("Peng · online", "Peng · GBDT / TabPFN"),
            ("Liu PIKAN · online", "Liu · PIKAN"),
            ("Wang PINN · online", "Wang · PINN4SOH"),
            ("Zhao PGKAN · online", "Zhao · PGKAN"),
            ("Yohannes · online · до заряда", "Yohannes · IAW-PI-EKAN, до заряда"),
            ("Yohannes · online · после заряда", "Yohannes · IAW-PI-EKAN, после заряда"),
        ],
        "Offline": [
            ("Liu PIKAN · offline", "Liu · минимумы таблицы 7.1"),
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
        lines.append("")
        if mode == "Online":
            paper_rmse = number(summary["Peng · online"][0].paper_rmse)
            lines.extend([f"В таблице 10 Peng опубликована RMSE (в среднем {paper_rmse} п.п.). Пара RMSE / MAPE в строке Peng получена при повторе авторских моделей. Тест Peng охватывает {peng_cycles} циклов. Число общих циклов в парных сравнениях с Liu и Wang — {matched_cycles}. Публичный тест изучался в ходе разработки.", ""])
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
