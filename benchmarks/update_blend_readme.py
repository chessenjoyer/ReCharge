"""Render or verify the SoH comparisons in the README from the released result tables."""

import argparse
import json

import numpy as np
import pandas as pd

from soh.constants import PROJECT_ROOT, PROCESSED_RESULTS
from soh.release.summary import read_best_observed
from results_analysis_code.article_tables import article_tables, summary_rows
from results_analysis_code.xjtu_2c_report import SELECTION, TEST_HEADER, VALID_HEADER, result_rows


def number(x):
    return f"{x:.3f}".replace(".", ",")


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


def blend_text(weights):
    if not weights or any(v <= 0 for v in weights.values()) or not np.isclose(sum(weights.values()), 1, rtol=0, atol=1e-5):
        raise ValueError("Expected positive model weights summing to one")
    parts = []
    for name, weight in sorted(weights.items(), key=lambda item: -item[1]):
        percent = f"{100 * weight:.2f}".rstrip("0").rstrip(".").replace(".", ",")
        parts.append(f"`{name}` {percent}%")
    return " + ".join(parts)


def article_blends(tables):
    root = PROCESSED_RESULTS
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
        "", "В каждой паре указаны RMSE (п.п. SoH) и MAPE (%), усреднённые по группам. Последний столбец показывает, "
        "в скольких группах обе тестовые ошибки снизились относительно предыдущего ансамбля ReCharge.",
        "", "| Протокол | До добавления сетей | После подбора ансамбля | Обе ошибки снизились |",
        "|---|---:|---:|---:|",
    ]
    for protocol, rows in data.groupby("protocol", sort=False):
        previous = rows[["previous_rmse", "previous_mape"]].to_numpy()
        current = rows[["our_rmse", "our_mape"]].to_numpy()
        old, new = mark_lowest(*(" / ".join(number(x) for x in pair.mean(axis=0)) for pair in (previous, current)))
        wins = ((previous - current) > 1e-6).all(axis=1).sum()
        lines.append(f"| {protocol.replace(' · online', '')} | {old} | {new} | {wins}/{len(rows)} |")
    lines += ["", "На архивных циклах Liu выигрыш заметнее всего. На основном тесте Peng средний выигрыш мал. "
              "У Yohannes средняя RMSE снизилась для обоих моментов оценки, а MAPE немного выросла. "
              "Для парных сравнений с переобученными Liu и Wang использованы одни и те же прогнозы ReCharge на общих циклах. "
              "Публичные тестовые батареи уже изучались в предыдущих экспериментах.",
              "", "![Изменение RMSE по группам Peng, Zhao и Yohannes. Положительное значение означает снижение ошибки.](processed_results/online_neural_blends/rmse_change.png)",
              "", "[Состав и веса ансамблей по группам](processed_results/online_neural_blends/comparisons.csv) · "
              "[Метрики отдельных моделей](processed_results/online_neural_blends/models.csv)"]
    return "\n".join(lines)


def papers_overview():
    tables = article_tables(PROCESSED_RESULTS)
    blends = article_blends(tables)
    lines = ["Режим относится к ReCharge. RMSE указана в процентных пунктах SoH, MAPE — в процентах. В сводке у каждой группы одинаковый вес. Состав модели выбирался отдельно для каждой группы. Последний столбец показывает пример для XJTU, а раскрываемые таблицы ниже — состав и веса для каждой строки с метриками."]
    def scores(row, prefix):
        return number(row[prefix + "_rmse"]) + " / " + number(row[prefix + "_mape"])
    lines += ["", "В составе ReCharge суффикс указывает параметр дерева. У `catboost_d6` глубина дерева равна 6. У `histgb_l31` каждое дерево может иметь до 31 листа. Лист — конечный узел, который задаёт поправку к прогнозу. [Параметры в коде](soh/peng_tuned_models.py)"]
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
    peng = comparisons()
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
    lines += ["", "В текущем online-прогоне к кандидатам добавлены LSTM, GRU, Transformer, KAN и PI-KAN. Размер подбирался для каждого разбиения на батареях разработки. У Yohannes до заряда доступны циклы до t−1, после заряда доступен и текущий цикл t. Для этого сравнения показан повтор IAW-PI-EKAN на соответствующих входах. [Сравнение с прежними ансамблями, составы и кривые валидации](processed_results/online_neural_blends/README.md)"]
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


def pair(row, model):
    return number(row[f"{model}_rmse_pp"]) + " / " + number(row[f"{model}_mape_pct"])


def comparisons():
    src = pd.read_csv(PROCESSED_RESULTS / "architecture_search/peng_tuned_comparison.csv").set_index("unit", verify_integrity=True)
    if len(src) != 11 or src.cycles.sum() != 68119 or src.test_cells.sum() != 82:
        raise ValueError("Unexpected strict-online cohort")
    return src


def scaling_comparison(highlight=False):
    suite = PROCESSED_RESULTS / "full_suite"
    ablation = pd.read_csv(PROCESSED_RESULTS / "architecture_search/mode_ablation.csv")
    blends = pd.read_csv(suite / "matched_modes.csv").query("role == 'blend'")
    fixed = ablation.set_index(["sensor_protocol", "age_protocol", "group"], verify_integrity=True)
    selected = blends.set_index(["mode", "group"], verify_integrity=True)
    columns = ["test_cells", "scored_rows"]
    reference = selected.loc["online", columns].sort_index()
    if len(reference) != 11 or tuple(reference.sum()) != (82, 68158):
        raise ValueError("Unexpected Liu evaluation cohort")
    audit = json.loads((suite / "matched_protocol.json").read_bytes())
    lines = ["", "### Как нормировка и возраст батареи меняют ошибку SoH", "",
             "На разбиениях Liu сравнили режимы на одних и тех же 82 тестовых батареях и 68 158 циклах. "
             "В online на каждом фолде по тренировочным батареям вычисляем минимум, максимум и медиану каждого признака. "
             "Медианой заполняем пропуски в уровнях сигналов. "
             "К валидационным и тестовым батареям применяем сохранённое преобразование. "
             "Значение за границами тренировочного диапазона может выйти за [−1, 1]. "
             "[Скейлер](soh/cycle_data.py) · [Подбор внутри фолда и применение на тесте](soh/architecture_search.py)", "",
             "Среднее по 11 группам. В каждой паре приведены RMSE в п.п. SoH и MAPE в %. "
             "У HistGB одинаковые гиперпараметры и seed 42, модель переобучена для каждой строки. "
             "Для ансамбля в каждом режиме заново выбраны модели и веса по валидации.", "",
             "| Масштабирование зарядных признаков | Возраст | HistGB | Ансамбль |",
             "|---|---|---:|---:|"]
    if highlight:
        weights = pd.read_csv(suite / "matched_weights.csv").query("group == 'XJTU_B1'").set_index(["mode", "model"], verify_integrity=True)
        lines[-2] += " Пример состава ансамбля для XJTU_B1 |"
        lines[-1] += "---|"
    cases = [("online", "online", "online"), ("offline", "online", "offline_scaling"),
             ("online", "offline", None), ("offline", "offline", "offline")]
    for sensors, age, mode in cases:
        hist = fixed.xs((sensors, age), level=("sensor_protocol", "age_protocol")).sort_index()
        if not hist[columns].equals(reference):
            raise ValueError("HistGB evaluation coverage differs across modes")
        result = "Опыт не проводился"
        if mode is not None:
            group = selected.loc[mode].sort_index()
            if not group[columns].equals(reference):
                raise ValueError("Ensemble evaluation coverage differs across modes")
            result = pair(group.mean(numeric_only=True), "macro")
        scale = "По тренировочным батареям" if sensors == "online" else "По полной записи каждой батареи"
        age_feature = "`t / 200`" if age == "online" else "`2t / t_last − 1`"
        h = pair(hist.mean(numeric_only=True), "macro")
        if highlight and mode is not None:
            h, result = mark_lowest(h, result)
        row = f"| {scale} | {age_feature} | {h} | {result} |"
        if highlight:
            example = blend_text(weights.loc[mode, "weight"].to_dict()) if mode else "—"
            row += f" {example} |"
        lines.append(row)
    lines += ["", "При одинаковом доступном возрасте обе ошибки HistGB ниже при нормировке по тренировочным батареям. "
              "У ансамбля две первые строки близки по качеству. Полный offline дополнительно раскрывает последний индекс записи "
              "`t_last`. В обработке сигналов offline меняются также отбор строк для расчёта границ, ограничение диапазона "
              "и заполнение пропусков. Поэтому разность строк включает весь этот набор изменений.",
              "", f"Для проверки доступности истории {audit['prefix_checks']} раз запись тестовой батареи обрезали и "
              f"повторно рассчитали online-признаки. Изменившихся строк в уже доступной истории — {audit['online_rows_changed']}. "
              "Оценка относится к завершённому зарядному участку текущего цикла. Перенос на произвольно прерванную зарядку "
              "и на парк заказчика требует проверки. [HistGB по группам](processed_results/architecture_search/mode_ablation.csv) · "
              "[Ансамбли по группам](processed_results/full_suite/matched_modes.csv) · [Протокол](processed_results/full_suite/matched_protocol.json)",
              "", "![Ошибки ансамблей в трёх режимах на одних циклах Liu](Figures/matched_modes_refit.png)"]
    paired = pd.read_csv(suite / "matched_liu_checkpoint.csv")
    lines += ["", "<details>", "<summary>Сопоставление с опубликованными весами Liu на общих циклах</summary>", "",
              "После авторской фильтрации у всех пяти вариантов остаётся 66 751 общий цикл. "
              "Взяли по одному опубликованному чекпойнту Liu для каждой группы и пересчитали ошибки по тем же меткам. "
              "Таблица 7.1 статьи отдельно усредняет авторские запуски.", "",
              "| Модель | Режим | Средняя RMSE, п.п. | Средняя MAPE, % |", "|---|---|---:|---:|"]
    for (model, mode), group in paired.groupby(["model", "mode"], sort=False):
        if group["group"].nunique() != 11 or group.scored_rows.sum() != 66751:
            raise ValueError("Unexpected coverage on the published Liu checkpoint")
        metrics = group.mean(numeric_only=True)
        lines.append(f"| {model} | `{mode}` | {number(metrics.macro_rmse_pp)} | {number(metrics.macro_mape_pct)} |")
    lines += ["", "ReCharge blend прошёл общий подбор для всех групп. ReCharge Liu offline использует ранее "
              "выбранные для отдельных групп модели с полной историей. Открытый тест уже изучался при их разработке. "
              "[Метрики каждой модели по группам](processed_results/full_suite/matched_liu_checkpoint.csv)", "", "</details>"]
    return lines


def format_table(table):
    both = ((table.blend_rmse_pp < table.single_rmse_pp) & (table.blend_mape_pct < table.single_mape_pct)).sum()
    wins = (table.blend_rmse_pp < table.peng_rmse_pp).sum()
    tabm = pd.read_csv(PROCESSED_RESULTS / "peng_tabm/summary.csv").set_index(["model", "unit"], verify_integrity=True)
    stack = tabm.loc["new_cell_bagged"].sort_index()
    paper = table.peng_rmse_pp.reindex(stack.index)
    interval = pd.read_csv(PROCESSED_RESULTS / "full_suite/tabm_paired_intervals.csv").query(
        "model == 'new_cell_bagged' and reference == 'prior_causal' and metric == 'rmse_pp'").iloc[0]
    lines = [
        f"**На 11 группах Peng** наименьшую среднюю ошибку дал ансамбль с подбором весов по батареям и TabM среди кандидатов — "
        f"**{number(stack.macro_rmse_pp.mean())} п.п. RMSE / {number(stack.macro_mape_pct.mean())}% MAPE**. "
        f"Предыдущий ансамбль с трендами дал {pair(table.mean(numeric_only=True), 'causal')}. "
        f"RMSE нового варианта ниже опубликованного минимума Peng в {stack.macro_rmse_pp.lt(paper).sum()} из 11 групп. "
        f"95%-й парный интервал изменения RMSE относительно предыдущего ансамбля составил "
        f"[{number(interval.lower_95)}; {number(interval.upper_95)}] п.п. и включает ноль. "
        "[Парная проверка по батареям](processed_results/full_suite/tabm_paired_intervals.csv)",
        "", "В каждой паре приведены RMSE в процентных пунктах SoH и MAPE в процентах. У Peng в таблице 10 опубликована RMSE. "
        "[Peng, таблица 10](https://www.mdpi.com/1996-1073/19/20/4805)",
        "", "| Группа | Модель Peng | Peng RMSE | Одиночная из 24 | Прежняя смесь с трендами | Смесь по батареям с кандидатом TabM | Выигрыш RMSE к Peng |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for unit, row in table.iterrows():
        extended = stack.loc[unit]
        change = f"{100*(1-extended.macro_rmse_pp/row.peng_rmse_pp):+.1f}%".replace(".", ",")
        lines.append(f"| {unit} | {row.peng_best_model} | {number(row.peng_rmse_pp)} | {pair(row, 'single')} | {pair(row, 'causal')} | {pair(extended, 'macro')} | {change} |")
    means = table.mean(numeric_only=True)
    stack_mean = stack.mean(numeric_only=True)
    lines.append(f"| **Среднее 11 групп** | По группе | {number(paper.mean())} | {pair(means, 'single')} | "
                 f"{pair(means, 'causal')} | **{pair(stack_mean, 'macro')}** | — |")
    gains = [f"{100*(1-stack_mean['macro_'+m]/means['single_'+m]):.1f}%".replace(".", ",")
             for m in ("rmse_pp", "mape_pct")]
    lines += ["", f"Относительно одиночной модели, выбранной по валидации, средняя RMSE снизилась на **{gains[0]}**, "
              f"MAPE — на **{gains[1]}**. Группы с RMSE ниже опубликованного минимума Peng — "
              + ", ".join(unit for unit in table.index if stack.at[unit, "macro_rmse_pp"] < paper[unit]) + "."]
    lines += [
        "", "Положительный процент означает снижение RMSE относительно минимума среди моделей статьи в этой группе. "
        "Веса подобраны на батареях разработки. Итог по группе — медиана пяти оценок на разных обучающих контекстах. "
        "В каждом запуске тестовые батареи имеют одинаковый вес. Всего в тесте 82 батареи и 68 119 циклов.",
        "", f"Последовательный подбор весов без TabM снизил обе ошибки относительно одиночной модели из 24 конфигураций в **{both} из 11** групп. "
        f"Его RMSE ниже минимума таблицы 10 Peng в **{wins} из 11** групп. При подборе весов по батареям из разработки "
        "по очереди исключают одну батарею и усредняют получившиеся веса. В смеси остаётся до пяти компонентов.",
        "", "![RMSE и MAPE на тесте Peng](Figures/online_blend_refit.png)",
        "", "<details>", "<summary>Одиночная модель и составы смесей для каждой группы</summary>",
        "", "| Группа | Одиночная из 24 | Последовательный подбор из 24 | Смесь по батареям с кандидатом TabM |", "|---|---|---|---|",
    ]
    stacks = {r["unit"]: r["cell_bagged"] for r in json.loads((PROCESSED_RESULTS / "peng_tabm/weights.json").read_bytes())}
    for unit, row in table.iterrows():
        def display(w):
            if not np.isclose(sum(w.values()), 1) or not 1 <= len(w) <= 5:
                raise ValueError(f"Invalid coefficients for {unit}")
            return " + ".join(f"{m} {v:.1%}" for m, v in sorted(w.items(), key=lambda item: -item[1]))
        lines.append(f"| {unit} | {row.selected_single} | {display(json.loads(row.components))} | {display(stacks[unit])} |")
    pi_groups = [unit for unit in table.index if "pi_rbf_trend" in stacks[unit]]
    tabm_groups = sum(any(k.startswith("tabm_") for k in w) for w in stacks.values())
    tabpfn_groups = sum(any(k.startswith("tabpfn_") for k in w) for w in stacks.values())
    rbf = pd.read_csv(PROCESSED_RESULTS / "architecture_search/peng_causal_physics.csv").set_index(
        ["model", "unit"], verify_integrity=True)
    errors = ["macro_rmse_pp", "macro_mape_pct"]
    penalized = rbf.loc["pi_rbf_trend", errors].sort_index()
    plain = rbf.loc["rbf_trend", errors].sort_index()
    helped = penalized.lt(plain).all(axis=1)
    lines += ["", "</details>", "",
              f"В итоговую смесь TabPFN вошёл в {tabpfn_groups} группах, TabM в {tabm_groups}. "
              f"PI-RBF с физическим штрафом получил положительный вес на {', '.join(pi_groups)}. "
              f"При одинаковых признаках и обучающих контекстах мягкий штраф за рост SoH между циклами снизил "
              f"обе ошибки самой RBF в **{helped.sum()} из {len(helped)}** групп. "
              "[Парный опыт со штрафом и без него](processed_results/architecture_search/peng_causal_physics.csv)",
              "", "[24 конфигурации и результаты подбора](benchmarks/PENG_TUNED.md) · "
              "[Метрики по seed и кандидатам](processed_results/architecture_search/peng_tuned_by_seed.csv) · "
              "[Сравнение режимов на одинаковых циклах](processed_results/full_suite/matched_modes.csv) · "
              "[Оригинальные сети Wang, Liu и PGKAN](processed_results/author_refit/README.md)"]
    fixed = pd.read_csv(PROCESSED_RESULTS / "full_suite/peng_article_refit.csv")
    fixed_wins = (fixed.rmse_gain_pct.gt(0) & fixed.mape_gain_pct.gt(0)).sum()
    expanded_wins = (fixed.tabm_stack_rmse_gain_pct.gt(0) & fixed.tabm_stack_mape_gain_pct.gt(0)).sum()
    lines += ["", f"Для расчёта **MAPE исходного подхода Peng** повторили 275 обучений авторских GBDT/Ridge "
              f"и 165 оценок TabPFN по пяти контекстам. Взяли именно ту конфигурацию, которая дала минимум RMSE в статье "
              f"для своей группы. Обе ошибки ниже этого локального повтора у последовательной смеси в {fixed_wins} из 11 групп, "
              f"у смеси по батареям с кандидатом TabM в {expanded_wins} из 11. "
              "Опубликованная RMSE и повторная оценка сохранены раздельно. "
              "[RMSE и MAPE лучшей конфигурации статьи по каждой группе](processed_results/full_suite/peng_article_refit.csv)"]
    lines += ["", "### Вклад TabM на тех же батареях", "",
              "В основной набор кандидатов добавили табличную нейросеть TabM. Два варианта входа сравнили на валидации. "
              "Таблица показывает среднее 11 групп при тех же пяти обучающих контекстах. "
              "Последний столбец считает группы, где расширение состава снизило обе ошибки.",
              "", "| Подбор весов | До добавления RMSE / MAPE | После добавления RMSE / MAPE | Обе ошибки ниже |",
              "|---|---:|---:|---:|"]
    for method, title in (("greedy","Последовательный"), ("cell_bagged","С исключением батарей")):
        old = tabm.loc[f"old_{method}"].sort_index()
        new = tabm.loc[f"new_{method}"].sort_index()
        if set(new.index) != set(table.index) or not old.index.equals(new.index):
            raise ValueError("Incomplete TabM comparison")
        cols = ["macro_rmse_pp","macro_mape_pct"]
        better = (new[cols] - old[cols]).lt(-1e-7).all(axis=1)
        lines.append(f"| {title} | {pair(old[cols].mean(), 'macro')} | {pair(new[cols].mean(), 'macro')} | {better.sum()} / 11 |")
    lines += ["", "[Одиночный TabM, RMSE и MAPE для каждой группы](processed_results/peng_tabm/summary.csv) · "
              "[Состав и веса всех проверенных смесей](processed_results/peng_tabm/weights.json) · "
              "[Реализация TabM авторов](https://github.com/yandex-research/tabm)"]
    lines.extend(scaling_comparison())
    yoh = pd.read_csv(PROCESSED_RESULTS / "yohannes_chemistries/summary.csv")
    lines += ["", "### Yohannes и IAW-PI-EKAN на восьми наборах",
              "", "Здесь каждая строка использует одни и те же батареи, номера циклов и метки для всех четырёх оценок. "
              "Ошибки объединены по циклам. У PI-EKAN усреднены прогнозы десяти выпущенных авторами сетей. "
              "В статье усредняются метрики этих сетей, что даёт по всем химиям **0,529 п.п. RMSE / 0,466% MAPE**. "
              "До зарядки использованы наблюдения до цикла t−1, после зарядки доступен завершённый цикл t. "
              "[Статья Yohannes](https://doi.org/10.1016/j.egyai.2026.100928)",
              "", "| Набор | Общие циклы | PI-EKAN ×10 | До зарядки | После зарядки | Offline |",
              "|---|---:|---:|---:|---:|---:|"]
    for dataset, data in yoh.groupby("dataset", sort=False):
        data = data.set_index("mode")
        row = data.loc["offline"]
        checkpoints = pair(row, "checkpoint_common")
        methods = " | ".join(pair(data.loc[m],"common") for m in ("online","after_charge","offline"))
        lines.append(f"| {dataset} | {int(row.common_rows)} | {checkpoints} | {methods} |")
    hnei = pd.read_csv(PROCESSED_RESULTS / "yohannes_chemistries/hnei_matched.csv").set_index("mode").loc["offline"]
    ymatched = pd.read_csv(PROCESSED_RESULTS / "yohannes_chemistries/matched_offline.csv")
    if len(ymatched) != ymatched.dataset.nunique() or len(ymatched) != 8 or not ymatched.exact_test_labels.all():
        raise ValueError("Missing Yohannes matched target")
    wins = (ymatched.rmse_pp.lt(ymatched.mean10_metrics_rmse_pp) & ymatched.mape_pct.lt(ymatched.mean10_metrics_mape_pct)).sum()
    comp = (ymatched.rmse_pp.lt(ymatched.mean10_forecasts_rmse_pp) & ymatched.mape_pct.lt(ymatched.mean10_forecasts_mape_pct)).sum()
    lines += ["", "Для HNEI строка выше использует окно PS-BO, которое даёт 1 199 тестовых меток до пересечения режимов. "
              "Отдельная сверка на фиксированном окне 30–70% воспроизвела все 1 202 архивные метки и прогнозы десяти авторских сетей. "
              f"В offline на этих 1 202 циклах смесь дала **{pair(hnei, 'shared')}**, средний прогноз авторских сетей — "
              f"**{pair(hnei, 'shared_author_ensemble')}**. У смеси ниже RMSE и выше MAPE. "
              "[Сопоставимые результаты HNEI](processed_results/yohannes_chemistries/hnei_matched.csv) · "
              "[Составы смесей, все метрики и размеры разбиений](processed_results/yohannes_chemistries/summary.csv) · "
              "[Смеси с заново обученной PI-EKAN](processed_results/yohannes_chemistries/refit_blend.csv) · "
              "[Результаты и графики для восьми химий](processed_results/yohannes_chemistries/README.md)"]
    lines += ["", "### Сопоставление с опубликованными прогнозами Yohannes", "",
              "Для этой проверки на всех восьми наборах восстановлены исходное окно заряда, тестовые строки и метки статьи. "
              f"Новый offline-ансамбль ниже по RMSE и MAPE в {wins}/8 случаях относительно среднего ошибок десяти авторских сетей "
              f"и в {comp}/8 относительно усреднения их прогнозов.",
              "", "| Набор | Циклы | IAW-PI-EKAN × 10, среднее ошибок | IAW-PI-EKAN × 10, средний прогноз | ReCharge с кандидатом PI-EKAN |",
              "|---|---:|---:|---:|---:|"]
    for row in ymatched.to_dict("records"):
        ours = f"{number(row['rmse_pp'])} / {number(row['mape_pct'])}"
        lines.append(f"| {row['dataset']} | {int(row['rows'])} | {pair(row, 'mean10_metrics')} | {pair(row, 'mean10_forecasts')} | {ours} |")
    lines += ["", "На XJTU/NCM также воспроизведена прежняя специализированная смесь, 0,494 п.п. RMSE / 0,416% MAPE "
              "на тех же 2 536 циклах. Ветку для режима 3C предложили после разбора открытого теста. "
              "В таблице выше показан результат общей процедуры выбора, применённой ко всем восьми наборам. "
              "[Воспроизведённая специализированная смесь](processed_results/full_refit/yohannes.csv) · "
              "[Точные метрики, выигрыш, состав и веса для каждой химии](processed_results/yohannes_chemistries/matched_offline.csv)"]
    lines += ["", "![Изменение RMSE и MAPE к двум авторским ориентирам. Положительное значение означает снижение ошибки.](Figures/yohannes_matched_gain.png)"]
    pooled = pd.read_csv(PROCESSED_RESULTS / "author_refit/pgkan_online.csv")
    lines += ["", "### PGKAN на авторских разбиениях", "",
              "Заново обучили оригинальную PGKAN и отдельно подобрали online-ансамбль на тех же батареях. "
              "В таблице метрики сверены на общих циклах при одинаковом номинале для расчёта SoH. "
              "Для XJTU и TJU обучено по одному общему ансамблю на датасет.",
              "", "| Набор | Батареи разработки / теста | Общие циклы | PGKAN RMSE / MAPE | Online RMSE / MAPE |",
              "|---|---:|---:|---:|---:|"]
    for row in pooled.to_dict("records"):
        lines.append(f"| {row['group']} | {row['dev_cells']} / {row['test_cells']} | {row['matched_cycles']} | "
                     f"{pair(row, 'author')} | {pair(row, 'online')} |")
    better_rmse = pooled.online_rmse_pp < pooled.author_rmse_pp
    better_mape = pooled.online_mape_pct < pooled.author_mape_pct
    lines += ["", "Обе ошибки ниже у ReCharge на " + ", ".join(pooled.loc[better_rmse & better_mape, "group"])
              + ". Обе ниже у PGKAN на " + ", ".join(pooled.loc[~better_rmse & ~better_mape, "group"])
              + ". На " + ", ".join(pooled.loc[better_rmse & ~better_mape, "group"]) + " у ReCharge ниже RMSE и выше MAPE.",
              "", "[Состав и веса каждой модели, общие и все доступные циклы](processed_results/author_refit/pgkan_online.csv) · "
              "[Zhao и др., PGKAN](https://doi.org/10.1016/j.est.2026.124768)"]
    authors = pd.read_csv(PROCESSED_RESULTS / "full_suite/online_authors.csv")
    lines += ["", "### Сравнение online-ансамбля с авторскими сетями на общем тесте", "",
              "Для каждой заново обученной сети взяты те же тестовые батареи и совпадающие метки на общих циклах. "
              "У сети один seed, у смеси медиана пяти обучающих контекстов. Объём и режим обучения различаются.",
              "", "| Авторская сеть | Группы с общим тестом | RMSE ниже у ReCharge | MAPE ниже | Обе ниже |",
              "|---|---:|---:|---:|---:|"]
    for key, name in (("liu","Liu PIKAN"), ("wang","Wang PINN"), ("pgkan","Zhao PGKAN")):
        scored = authors.loc[(authors.author == key) & authors.scored]
        lower_rmse = scored.online_rmse_pp < scored.author_rmse_pp
        lower_mape = scored.online_mape_pct < scored.author_mape_pct
        lines.append(f"| {name} | {len(scored)} / 11 | {lower_rmse.sum()} | {lower_mape.sum()} | {(lower_rmse & lower_mape).sum()} |")
    lines += ["", "Девять отдельных батчей XJTU и TJU у Peng имеют другие тестовые когорты, чем объединённые XJTU и TJU у PGKAN. "
              "Для них используйте сравнение четырёх наборов в предыдущей таблице. "
              "[Все 33 проверки, причины пропусков и состав моделей](processed_results/full_suite/online_authors.csv)"]
    archive = pd.read_csv(PROCESSED_RESULTS / "author_refit/wang_archive.csv")
    lines += ["", f"Отдельное **ретроспективное сравнение с архивом Wang** охватывает {len(archive)} групп. "
              f"У исторических моделей ReCharge обе ошибки ниже в {int(archive.recharge_lower_on_both_runs.sum())} "
              f"из {int(archive.experiments.sum())} сопоставлений с отдельными авторскими запусками. "
              "В этом опыте доступна полная запись батареи, а открытый тест уже изучался при разработке. "
              "[Архивные результаты Wang, разброс и ошибки ReCharge](processed_results/author_refit/wang_archive.csv)"]
    originals = pd.read_csv(PROCESSED_RESULTS / "author_refit/metrics.csv")
    controls = pd.read_csv(PROCESSED_RESULTS / "full_suite/controls.csv")
    lines += ["", f"**Проверка воспроизводимости.** С seed 42 заново обучено {len(originals)} авторских сетей Liu, Wang и Zhao. "
              f"В {int(controls.reproduced_within_1e_6.sum())} из {len(controls)} контрольных серий ReCharge расхождение "
              "обеих метрик с сохранёнными результатами не превысило 0,000001. Для повторения авторских запусков "
              "в манифесте указаны ревизия исходников и устройство. "
              "[Манифест обучений](processed_results/author_refit/metrics.csv) · [Сверка контрольных серий](processed_results/full_suite/controls.csv)"]
    return "\n".join(lines)


def overview(base):
    initial = pd.read_csv(PROCESSED_RESULTS / "peng_tabm/summary.csv").query("model == 'new_cell_bagged'").set_index("unit")
    folder = PROCESSED_RESULTS / "peng_online_challenge"
    prior = pd.read_csv(folder / "extended_comparison.csv").set_index("unit", verify_integrity=True)
    scores = pd.read_csv(folder / "similarity_comparison.csv").set_index("unit", verify_integrity=True)
    per_seed = pd.read_csv(folder / "similarity_by_seed.csv")
    counts = per_seed.query("model == 'current' and seed == 0").set_index("unit", verify_integrity=True)
    metrics = ["macro_rmse_pp", "macro_mape_pct"]
    for role, prefix in (("current", "current_"), ("challenger", "new_")):
        rows = per_seed[per_seed.model == role].set_index(["unit", "seed"], verify_integrity=True)
        expected = pd.MultiIndex.from_product([scores.index, range(5)], names=["unit", "seed"])
        if not rows.index.sort_values().equals(expected.sort_values()):
            raise ValueError("Incomplete paired challenge seeds")
        medians = rows[metrics].groupby(level="unit").median().loc[scores.index]
        np.testing.assert_allclose(medians, scores[[prefix+m for m in metrics]], atol=1e-10, rtol=0)
    missed = initial.index[initial.macro_rmse_pp > base.peng_rmse_pp.reindex(initial.index)]
    if set(missed) != set(scores.index) or len(scores) != 6:
        raise ValueError("Challenger must cover all originally losing groups")
    for key in ("rmse_pp", "mape_pct"):
        np.testing.assert_allclose(prior.loc[scores.index,"current_macro_"+key], initial.loc[scores.index, "macro_"+key], atol=1e-8, rtol=0)
        np.testing.assert_allclose(scores["current_macro_"+key], prior.loc[scores.index,"new_macro_"+key], atol=1e-8, rtol=0)
    initial_means = initial.mean(numeric_only=True)
    previous = base.mean(numeric_only=True)
    rmse = mark_lowest(number(previous.single_rmse_pp), number(previous.causal_rmse_pp), number(initial_means.macro_rmse_pp))
    mape = mark_lowest(number(previous.single_mape_pct), number(previous.causal_mape_pct), number(initial_means.macro_mape_pct))
    lines = ["На 82 тестовых батареях Peng проверили 68 119 циклов. Для каждой батареи рассчитали RMSE и MAPE, "
             "усреднили по батареям внутри группы и взяли медиану пяти обучающих контекстов. В таблице у 11 групп равный вес.", "",
             "| Online-модель | RMSE, п.п. SoH ↓ | MAPE, % ↓ |",
             "|---|---:|---:|",
             f"| Одиночная модель, выбранная на валидации | {rmse[0]} | {mape[0]} |",
             f"| Предыдущий ансамбль с трендами | {rmse[1]} | {mape[1]} |",
             f"| Ансамбль до добавления последовательных сетей, до пяти компонентов | {rmse[2]} | {mape[2]} |", "",
             "В этом прогоне RMSE ансамбля была ниже опубликованного минимума Peng в 5 из 11 групп. По сравнению с предыдущим ансамблем "
             "95%-й парный интервал изменения средней RMSE включает ноль. [Все 11 групп, составы и график](BENCHMARKS.md#результаты-полного-прогона)", "",
             "### Подбор по сходству ячеек на шести группах", "",
             "Эта таблица фиксирует опыт с подбором по сходству ячеек до добавления последовательных сетей. [Повторный подбор на тех же шести группах с LSTM, GRU, Transformer, KAN и PI-KAN](processed_results/online_neural_blends/README.md#peng--с-учётом-сходства)", "",
             "На шести группах первого эксперимента проверили, помогает ли новой батарее опыт похожих тренировочных ячеек. "
             "Сходство определяли по медиане зарядных признаков за первые восемь доступных циклов. До восьмого цикла "
             "использовалась только уже наблюдаемая часть. Новые скейлеры обучены на тренировочном контексте. "
             "Каждая пара в таблице — **RMSE в п.п. SoH / MAPE в %**. В статье Peng для этого сравнения опубликована RMSE.", "",
             "| Группа | Батарей в тесте | Модель Peng | Peng RMSE | Прошлый эксперимент | Подбор с учётом сходства | Изменение на тесте | Состав ReCharge после подбора |",
             "|---|---:|---|---:|---:|---:|---|---|"]
    plans = {p["unit"]: p for p in json.loads((folder / "similarity_selection.json").read_bytes())}
    diff = scores[["new_macro_rmse_pp", "new_macro_mape_pct"]].to_numpy() - scores[["current_macro_rmse_pp","current_macro_mape_pct"]].to_numpy()
    tolerance = 1e-7
    for (unit, row), delta in zip(scores.iterrows(), diff, strict=True):
        label = ("Обе ниже" if (delta < -tolerance).all() else "Обе выше" if (delta > tolerance).all()
                 else "Совпали" if (np.abs(delta) <= tolerance).all() else "Разнонаправленное")
        metrics_text = " | ".join(mark_lowest(number(row.peng_rmse_pp), pair(row,"current_macro"), pair(row,"new_macro")))
        plan = plans[unit]
        models = blend_text(plan["weights"])
        if plan["span"] > 1:
            models += f". Сглаживание EMA, span {plan['span']}, с поправкой на запаздывание"
        lines.append(f"| {unit} | {counts.at[unit,'test_cells']} | {base.at[unit,'peng_best_model']} | {metrics_text} | {label} | {models} |")
    means = scores.mean(numeric_only=True)
    mean_metrics = " | ".join(mark_lowest(number(means.peng_rmse_pp), pair(means,"current_macro"), pair(means,"new_macro")))
    lines += [f"| Среднее шести | {counts.test_cells.sum()} всего | По группе | {mean_metrics} | | Свой состав для каждой группы |",
              "", f"Обе ошибки снизились в **{(diff < -tolerance).all(axis=1).sum()} из 6** групп. "
              f"Новый вариант превзошёл опубликованную RMSE Peng в **{(scores.new_macro_rmse_pp < scores.peng_rmse_pp).sum()} из 6**. "
              "Группы выбраны после просмотра прежнего публичного теста. Для оценки переноса потребуется новая выборка батарей. "
              "[Контроль с равными весами батарей, предыдущие опыты и результаты по seed](processed_results/peng_online_challenge/README.md)",
              "", "![Изменение RMSE и MAPE по шести группам. Справа от нуля ошибка уменьшилась.](Figures/online_challenge.png)"]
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


def xjtu_gap():
    folder = "processed_results/peng_online_challenge/xjtu_2c"
    test_rows, valid_rows = result_rows(PROJECT_ROOT / folder)
    test_rows = [row[:2] + mark_lowest(*row[2:]) for row in test_rows]
    best_rmse, best_mape = [mark_lowest(*(row[i] for row in valid_rows)) for i in (1, 2)]
    valid_rows = [[row[0], r, m] for row, r, m in zip(valid_rows, best_rmse, best_mape, strict=True)]
    def markdown_table(header, data):
        return ["| " + " | ".join(row) + " |" for row in
                [header, ["---"] + ["---:"] * (len(header) - 1), *data]]
    return "\n".join([
        "В online-режиме на ячейке № 4 у ReCharge ниже RMSE, а на ячейке № 8 обе ошибки выше. В каждой паре приведены RMSE в п.п. SoH и MAPE в процентах. Для группы берётся медиана пяти прогонов после усреднения по батареям.",
        "", *markdown_table(TEST_HEADER, test_rows), "",
        "GBDT в таблице — локальный повтор авторской модели. У Peng в таблице 10 опубликована RMSE 0,830 п.п. На первых 30 зарядах ячейки № 8 у ReCharge ниже RMSE (0,349 против 0,589 п.п.). В последней трети все пять компонентов ансамбля занижают SoH: средняя ошибка ReCharge −2,48 п.п., GBDT −1,33 п.п.",
        "", f"![Измеренный SoH, прогнозы и ошибки по циклам двух ячеек XJTU-2C]({folder}/cycle_errors.png)",
        "", "**Проверка поправки.** На шести батареях разработки сравнили 29 вариантов в трёх фолдах, каждый раз откладывая две ячейки целиком.",
        "", *markdown_table(VALID_HEADER, valid_rows), "",
        "На поздних циклах знак смещения различался между валидационными ячейками. Поправка на возраст и замена компонента на GBDT не улучшили обе метрики. Веса ансамбля сохранили. "
        f"[Все варианты и прогнозы по циклам]({folder}/README.md)", "",
        "### Как в статьях выбиралась лучшая модель", "",
        "| Работа | Критерий выбора |", "|---|---|",
        *[f"| {author} | {explanation} [Источник]({url}) |" for author, explanation, url in SELECTION], "",
        "Опубликованный минимум Peng — результат сравнения конфигураций на тесте. В ReCharge правило выбора поправки применялось к валидационным батареям. Для проверки переноса поправки потребуется новая выборка, поскольку исходная гипотеза возникла при разборе публичного теста."
    ])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    base = comparisons()
    update_block(PROJECT_ROOT / "README.md", "latest-online", latest_online(), args.check)
    update_block(PROJECT_ROOT / "README.md", "article-comparison", papers_overview(), args.check)
    update_block(PROJECT_ROOT / "README.md", "xjtu-2c", xjtu_gap(), args.check)
    update_block(PROJECT_ROOT / "BENCHMARKS.md", "full-suite", format_table(base), args.check)
    update_block(PROJECT_ROOT / "README.md", "overview", overview(base), args.check)
    scaling = scaling_comparison(highlight=True)
    start = next(i for i, line in enumerate(scaling) if line.startswith("| Масштабирование"))
    end = scaling.index("", start)
    update_block(PROJECT_ROOT / "README.md", "scaling-summary", "\n".join(
        ["Результаты на 68 158 общих циклах Liu. В каждой паре приведены RMSE / MAPE. Числа усреднены по 11 группам. Для каждой группы веса подбирались заново в каждом режиме. [Составы всех групп по режимам](processed_results/full_suite/matched_weights.csv)", "", *scaling[start:end]]), args.check)


if __name__ == "__main__":
    main()
