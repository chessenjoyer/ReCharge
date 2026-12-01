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


def latest_online():
    folder = PROCESSED_RESULTS / "online_neural_blends"
    data = pd.read_csv(folder / "comparisons.csv")
    curves = pd.read_csv(folder / "capacity_curves.csv")
    shared = (curves.protocol == "Liu (архив)") & curves.group.isin(["MIT", "HUST"])
    distinct = curves.loc[~shared]
    cases = len(distinct[["protocol", "group"]].drop_duplicates())
    lines = [
        f"Проверили {len(distinct)} конфигураций LSTM, GRU, Transformer, KAN и PI-KAN на {cases} разбиениях и вариантах входа. "
        "Новые сети получают окно из десяти доступных наблюдений одной ячейки. Размер сети и веса ансамбля выбирали на валидационных батареях. "
        "Бюджет удваивали с 20 тыс. параметров до двух шагов подряд без улучшения критерия на 2%. "
        "Критерий — геометрическое среднее RMSE и MAPE.",
        "", "Каждая точка на графике показывает ошибку на тестовых батареях одной группы. Для Peng мы повторили модель с наименьшей RMSE в таблице 10 статьи для этой группы. Размер сети и веса ReCharge выбраны по валидации. Публичный тест уже изучался в ходе разработки.",
        "", "![Тестовые RMSE и MAPE ReCharge и моделей Peng по группам](processed_results/online_neural_blends/peng_current.png)",
    ]
    followup = data.loc[data.protocol == "Peng · с учётом сходства"]
    r = followup.mean(numeric_only=True)
    lines += ["", f"В отдельной проверке с подбором по сходству ячеек на {len(followup)} группах ReCharge получил {number(r.our_rmse)} п.п. RMSE и {number(r.our_mape)}% MAPE. Эти группы выбраны после анализа публичного теста. Основной результат Peng ниже охватывает все 11 групп.",
              "", "[Метрики и составы ансамблей](processed_results/online_neural_blends/comparisons.csv) · [Одиночные модели](processed_results/online_neural_blends/models.csv)"]
    return "\n".join(lines)


def papers_overview():
    tables = article_tables(PROCESSED_RESULTS)
    blends = article_blends(tables, PROCESSED_RESULTS)
    lines = ["Режим относится к ReCharge. RMSE указана в процентных пунктах SoH, MAPE — в процентах. В сводке у каждой группы одинаковый вес. Состав модели выбирался отдельно для каждой группы. Последний столбец показывает пример для XJTU, а раскрываемые таблицы ниже — состав и веса для каждой строки с метриками."]
    def scores(row, prefix):
        return number(row[prefix + "_rmse"]) + " / " + number(row[prefix + "_mape"])
    lines += ["", "В составе ReCharge суффикс указывает параметр дерева. У `catboost_d6` глубина дерева равна 6. У `histgb_l31` каждое дерево может иметь до 31 листа. Лист — конечный узел, который задаёт поправку к прогнозу. [Параметры в коде](soh/peng/tuned_models.py)"]
    for mode, heading in [("online", "Online — оценка по доступной истории"), ("offline", "Offline — анализ полной записи батареи")]:
        lines += ["", "### " + heading, "",
                  ("Скейлер обучен на тренировочных батареях. После заряда доступны текущий и предыдущие циклы. В варианте Yohannes до заряда история заканчивается предыдущим циклом."
                   if mode == "online" else "Обработка признаков может использовать будущие циклы тестовой батареи. Эти цифры относятся к ретроспективной оценке."),
                  "", "| Исследование | Модель авторов | Автор RMSE / MAPE | ReCharge RMSE / MAPE | Обе ниже | Пример состава ReCharge для XJTU |", "|---|---|---:|---:|---:|---|"]
        for name, means, count in summary_rows(tables):
            if f" · {mode}" in name:
                metrics = " | ".join(mark_lowest(scores(means, "author"), scores(means, "our")))
                group = next(g for g in ("XJTU-2C", "XJTU_B1", "XJTU", "NCM") if g in blends[name])
                if name == "Peng · online":
                    author_model = "GBDT или TabPFN по группе (табл. 10)"
                elif name == "Liu PIKAN · offline":
                    author_model = "Минимум по каждой метрике и группе (табл. 7.1)"
                else:
                    author_model = ", ".join(tables[name].author_model.unique())
                lines.append(f"| {name.replace(' · ' + mode, '')} | {author_model} | {metrics} | {count} | {group}: {blends[name][group]} |")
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
    lines += ["", "### Что совпадает с протоколами статей", "",
              "| Сравнение | Что совпадает | Что учитывать при чтении метрик |",
              "|---|---|---|",
              f"| Peng, таблица 10 (online) | {len(peng)} групп, {peng.test_cells.sum()} тестовые батареи и {peng_cycles} циклов. В Pipeline B границы нормировки берутся с обучающих батарей, индекс сохранённой записи делится на 200. | Ошибку сначала считают по каждой батарее, затем усредняют по группе и берут медиану пяти запусков. ReCharge подбирает состав ансамбля на валидации. В статье опубликована RMSE. Колонка «Автор RMSE / MAPE» показывает наш повтор победителя таблицы 10. [Статья Peng](https://www.mdpi.com/1996-1073/19/20/4805) · [Метрики статьи и повтора](processed_results/full_suite/peng_article_refit.csv) |",
              f"| Liu PIKAN и Wang PINN4SOH, online | У каждого автора совпали списки батарей разработки и теста во всех {len(shared)} группах. Ошибки обеих сторон пересчитаны на {matched_cycles} общих циклах с проверкой меток SoH. | Авторские сети переобучены с seed 42 и исходной обработкой полной записи. ReCharge использует доступную к моменту оценки историю. Разница в ошибке отражает и выбор модели, и доступ к данным. [Сверка батарей, циклов и меток](processed_results/full_suite/online_authors.csv) |",
              "| Liu PIKAN (архив), online | Прогнозы отдельно сопоставлены с сохранённым чекпойнтом Liu по ключу «батарея, цикл» и значению SoH. | Авторская колонка относится к архивным весам. В offline-строке Liu ориентир другой — опубликованный минимум таблицы 7.1 отдельно по каждой метрике. [Сверка с чекпойнтом](processed_results/full_suite/matched_liu_checkpoint.csv) · [Таблица 7.1](processed_results/full_refit/liu.csv) |",
              "| Zhao PGKAN | ReCharge обучен отдельно на четырёх разбиениях Zhao, с теми же тестовыми батареями и номинальной ёмкостью для расчёта SoH. Ошибки пересчитаны на общих циклах. | У Zhao все батчи XJTU образуют одну группу, а батчи TJU — другую. В таблице сравниваются результаты на этих объединённых группах. [Батареи и циклы по четырём разбиениям](processed_results/author_refit/pgkan_online.csv) |",
              "| Yohannes IAW-PI-EKAN | В итоговом offline-сравнении тестовые метки совпали с архивом на восьми наборах. | Для offline отдельно указаны средняя ошибка десяти авторских сетей и ошибка их усреднённого прогноза. Для online ориентир — локальный повтор IAW-PI-EKAN на доступных входах до или после текущего заряда. [Сверка с архивом](processed_results/yohannes_chemistries/matched_offline.csv) · [Online-повтор](processed_results/online_neural_blends/comparisons.csv) |",
              "", f"**Пример XJTU-2C (XJTU B1).** На тех же двух тестовых ячейках Peng оценивает {example.online_rows} циклов. После сопоставления с Liu остаётся {example.shared_rows} общих циклов. У одного и того же ансамбля ReCharge RMSE составляет {number(tables['Peng · online'].set_index('group').at['XJTU-2C', 'our_rmse'])} п.п. на первом наборе строк и {number(tables['Liu PIKAN · online'].set_index('group').at['XJTU_B1', 'our_rmse'])} п.п. на втором. Внутри каждой пары обе стороны оценены на одних строках. [Метрики по группам](processed_results/online_neural_blends/comparisons.csv)",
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
    lines += ["", "Вес компонента округлён до сотых процента. В названиях `raw` означает признаки текущего заряда, `history` — использование истории, `trend` — признаки тренда. У TabM указан общий вес двух голов. Две offline-строки Yohannes используют одну смесь ReCharge и разные авторские ориентиры. [Веса online по всем группам](processed_results/online_neural_blends/comparisons.csv) · [Компоненты Yohannes offline](processed_results/yohannes_chemistries/matched_offline.csv) · [Модели offline на разбиениях Liu](processed_results/full_history/README.md#состав-моделей-в-readme)"]
    return "\n".join(lines)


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
    update_block(PROJECT_ROOT / "README.md", "latest-online", latest_online(), args.check)
    update_block(PROJECT_ROOT / "README.md", "article-comparison", papers_overview(), args.check)
    update_block(PROJECT_ROOT / "BENCHMARKS.md", "full-suite", format_history(base), args.check)


if __name__ == "__main__":
    main()
