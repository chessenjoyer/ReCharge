"""Render or verify the SoH comparisons in the README from the released result tables."""

import argparse
import json

import numpy as np
import pandas as pd

from soh.constants import PROJECT_ROOT, PROCESSED_RESULTS


def number(x):
    return f"{x:.3f}".replace(".", ",")


def pair(row, model):
    return number(row[f"{model}_rmse_pp"]) + " / " + number(row[f"{model}_mape_pct"])


def comparisons():
    src = pd.read_csv(PROCESSED_RESULTS / "architecture_search/peng_tuned_comparison.csv").set_index("unit", verify_integrity=True)
    if len(src) != 11 or src.cycles.sum() != 68119 or src.test_cells.sum() != 82:
        raise ValueError("Unexpected strict-online cohort")
    return src


def scaling_comparison():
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
        lines.append(f"| {scale} | {age_feature} | {pair(hist.mean(numeric_only=True), 'macro')} | {result} |")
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
        "", "| Группа | Peng RMSE | Одиночная из 24 | Прежняя смесь с трендами | Смесь по батареям с кандидатом TabM | Выигрыш RMSE к Peng |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for unit, row in table.iterrows():
        extended = stack.loc[unit]
        change = f"{100*(1-extended.macro_rmse_pp/row.peng_rmse_pp):+.1f}%".replace(".", ",")
        lines.append(f"| {unit} | {number(row.peng_rmse_pp)} | {pair(row, 'single')} | {pair(row, 'causal')} | {pair(extended, 'macro')} | {change} |")
    means = table.mean(numeric_only=True)
    stack_mean = stack.mean(numeric_only=True)
    lines.append(f"| **Среднее 11 групп** | {number(paper.mean())} | {pair(means, 'single')} | "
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
              "", "| Набор | Циклы | Статья, среднее ошибок | Ансамбль авторов | ReCharge с кандидатом PI-EKAN |",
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = PROJECT_ROOT / "README.md"
    text = path.read_text(encoding="utf8")
    start, end = "<!-- full-suite:start -->", "<!-- full-suite:end -->"
    before, rest = text.split(start)
    existing, after = rest.split(end)
    block = "\n\n" + format_table(comparisons()) + "\n\n"
    if args.check:
        if existing != block:
            raise ValueError("The README comparison differs from the released metrics")
    else:
        path.write_text(before + start + block + end + after, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
