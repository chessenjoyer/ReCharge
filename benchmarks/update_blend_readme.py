"""Render or verify the SoH comparisons in the README from the released result tables."""

import argparse
import json

import numpy as np
import pandas as pd

from soh.constants import MAX_ENSEMBLE_MODELS, PROJECT_ROOT, PROCESSED_RESULTS
from soh.metrics import pool_error_summaries
from soh.peng.ensemble import component_count
from soh.yohannes.chemistry_data import FOLDERS as YOHANNES_DATASETS
from results_analysis_code.article_tables import article_blends, article_tables, blend_text, number, peng_cohort
from results_analysis_code.benchmark_history import format_history
from results_analysis_code import published_table as publication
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


def paired_cells(row, *methods):
    """Bold each metric within one split only; missing validation remains explicit."""
    formatted = [[] for _ in methods]
    for label, suffix in (("В", "_val"), ("Т", "")):
        pairs = {}
        for i, method in enumerate(methods):
            scores = [row.get(f"{method}{suffix}_{metric}", np.nan) for metric in ("rmse", "mape")]
            if np.isfinite(scores).all():
                pairs[i] = " / ".join(f"{v:.4f}".replace(".", ",") for v in scores)
            elif any(np.isfinite(scores)):
                raise ValueError(f"Incomplete RMSE / MAPE pair for {method}")
        values = dict(zip(pairs, mark_lowest(*pairs.values()), strict=True))
        for i, cell in enumerate(formatted):
            cell.append(f"{label} {values.get(i, '—')}")
    return ["<br>".join(cell) for cell in formatted]


def overall_scores(groups):
    """Pool validation cycles across groups, but preserve equal test-group weighting."""
    counts = groups.validation_rows.to_numpy(dtype=float)
    if not np.isfinite(counts).all() or (counts <= 0).any():
        raise ValueError("Missing validation cycle counts")
    total = groups.mean(numeric_only=True, skipna=False)
    for column in groups.filter(regex="_val_rmse$"):
        mate = column.removesuffix("_rmse") + "_mape"
        parts = pd.DataFrame({"rows": counts, "rmse_pp": groups[column], "mape_pct": groups[mate]})
        if np.isfinite(parts).all().all():
            pooled = pool_error_summaries(parts)
            total[column], total[mate] = pooled.rmse_pp, pooled.mape_pct
    return total


def article_cells(row, *methods):
    """Keep local validation separate from the measurements transcribed from the paper."""
    local = paired_cells(row, *methods)
    test = publication.tests(row, methods)
    published_val = [row.get(k, np.nan) for k in ("paper_val_rmse_pp", "paper_val_mape_pct")]
    val = " / ".join(publication.decimal(v, 4) if pd.notna(v) else "—" for v in published_val)
    first = f"В {val if any(pd.notna(v) for v in published_val) else '—'}<br>Т {test[0]}"
    return [first, *(v.partition("<br>")[0] + "<br>Т " + t for v, t in zip(local, test[1:], strict=True))]


def attach_singles(tables):
    folder = PROCESSED_RESULTS / "selections"
    sources = pd.concat([pd.read_csv(folder / name) for name in ("article_singles.csv", "offline_single.csv")])
    if not sources.validation_aggregation.eq("pooled_cycles").all():
        raise ValueError("Recompute single-model validation over all held-out cycles")
    sources = sources.rename(columns={"model": "single_model", "rmse_pp": "single_rmse", "mape_pct": "single_mape",
                                     "validation_rmse_pp": "single_val_rmse", "validation_mape_pct": "single_val_mape"})
    key = ["protocol", "group"]
    extra = pd.read_csv(folder / "protocol_validation.csv")
    peng = pd.read_csv(folder / "peng_author_validation.csv").assign(protocol="Peng · online")
    if len(peng) != 11 or not np.isfinite(peng[["author_val_rmse", "author_val_mape"]]).all().all():
        raise ValueError("Missing validation of Peng's model on held-out development cells")
    extra = pd.concat([extra, peng]).set_index(key, verify_integrity=True)
    sources = sources.set_index(key, verify_integrity=True)
    if not extra.index.isin(sources.index).all():
        raise ValueError("Unexpected validation groups")
    for col in ["our_val_rmse", "our_val_mape", "author_val_rmse", "author_val_mape", "validation_rows"]:
        prior = sources[col]
        supplied = extra[col].reindex(sources.index)
        overlap = prior.notna() & supplied.notna()
        np.testing.assert_allclose(prior[overlap], supplied[overlap], atol=1e-6, rtol=0)
        sources[col] = np.where(prior.notna(), prior, supplied)
    sources = sources.reset_index()
    for name, table in tables.items():
        single = sources.loc[sources.protocol.eq(name), ["group", "single_model", "single_rmse", "single_mape",
            "single_val_rmse", "single_val_mape", "author_val_rmse", "author_val_mape", "our_val_rmse", "our_val_mape", "validation_rows"]]
        if set(single.group) != set(table.group) or single.iloc[:, :6].isna().any().any():
            raise ValueError(f"{name}: missing paired single-model results")
        tables[name] = table.merge(single, on="group", validate="one_to_one")


def dataset_table(data, blends, *, yohannes=False):
    """Render paired held-out RMSE / MAPE with the validation-selected model."""
    lines = [
        publication.sources(data), "",
        "| Датасет / группа | Модель в статье | Статья, RMSE / MAPE | Ансамбль ReCharge, RMSE / MAPE | Лучшая одиночная по валидации, RMSE / MAPE | Итоговый ансамбль ReCharge |",
        "|---|---|---:|---:|---|---|",
    ]

    for _, row in data.iterrows():
        group = row["group"]
        label = YOHANNES_DATASETS[group] if yohannes else group
        author, blend, single = article_cells(row, "our", "single")
        model = row.paper_model if pd.notna(row.paper_model) else "—"
        lines.append(f"| {label} | {model} | {author} | {blend} | {row.single_model}<br>{single} | {blends[group]} |")
    means = publication.summary(data, overall_scores(data))
    scores = " | ".join(article_cells(means, "our", "single"))
    lines.append(f"| **В по всем циклам · Т в среднем по группам** | — | {scores} | — |")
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
    ref = reference.set_index("group")
    keep = ref.filter(regex="^(single|our_val|author_val|validation_rows|paper_|comparable_)")
    data = data.drop(columns="paper_model").join(keep, validate="one_to_one")
    data = data.rename(columns={f"{old}_{metric}": f"{new}_{metric}" for old, new in (("our_val","current_val"), ("author_val","peng_val")) for metric in ("rmse","mape")})
    for method in ("peng", "current", "selected"):
        data[f"{method}_rmse"] = data[f"{method}_rmse_pp"]
        data[f"{method}_mape"] = data[f"{method}_mape_pct"]
    val = pd.read_csv(folder / "by_group_validation.csv").set_index("group", verify_integrity=True)
    if set(val.index) != set(data.index) or not val.validation_rows.gt(0).all():
        raise ValueError("Incomplete pooled Peng validation")
    val = val.loc[data.index]
    np.testing.assert_array_equal(val.validation_rows, data.validation_rows)
    previous_scores = ["current_val_rmse", "current_val_mape"]
    np.testing.assert_allclose(val[previous_scores], data[previous_scores], rtol=0, atol=1e-8)
    data = data.join(val[["selected_val_rmse", "selected_val_mape"]], validate="one_to_one")
    lines = [publication.sources(reference), "",
             "| Группа | Модель Peng | Статья, таблица 10 · RMSE / MAPE | Исходный ансамбль (архив) | После добавления CNN в подбор | Лучшая одиночная по валидации, RMSE / MAPE | Выбранные модели и веса |",
             "|---|---|---:|---:|---:|---|---|"]

    def row_scores(row):
        author, old, updated, single = article_cells(row, "current", "selected", "single")
        name = f"{row['single_model']}<br>" if "single_model" in row else ""
        return " | ".join([author, old, updated, name + single])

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
            recipe += "<br>Сохранены исходные сенсорные модели"
        lines.append(f"| {group} | {row.paper_model} | {row_scores(row)} | {recipe} |")
    data.attrs.update(reference.attrs)
    means = publication.summary(data, overall_scores(data))
    lines.append(f"| **В по всем циклам · Т в среднем по 11 группам** | — | {row_scores(means)} | — |")
    wins = publication.wins(data, "selected")
    peng, selected, single = article_cells(means, "selected", "single")
    n = f"{int(val.validation_rows.sum()):,}".replace(",", " ")
    overview = f"| Bo Peng · GBDT / TabPFN · после добавления CNN в подбор<br>В: {n} циклов | {peng} | {selected} | {single} | {wins} |"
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
        "**Yohannes на восьми наборах.** В режиме «после» добавляется первая запись каждой батареи, поэтому разница ошибок зависит также от состава тестовых строк. Значения из статьи и условия их применимости указаны в раскрывающихся таблицах ниже.", "",
        "| Датасет | Статья для режима «до» | Ансамбль до заряда | Лучшая одиночная до заряда | Статья для режима «после» | Ансамбль после заряда | Лучшая одиночная после заряда |",
        "|---|---:|---:|---|---:|---:|---|",
    ]
    total_name = "В по всем циклам · Т в среднем по группам"
    for group in [*before.index, total_name]:
        cells = []
        for frame in (before, after):
            row = publication.summary(frame, overall_scores(frame)) if group == total_name else frame.loc[group]
            author, blend, single = article_cells(row, "our", "single")
            name = "" if group == total_name else f"{row.single_model}<br>"
            cells.extend([author, blend, name + single])
        lines.append(f"| {YOHANNES_DATASETS.get(group, group)} | " + " | ".join(cells) + " |")
    return lines


def papers_overview():
    tables = article_tables(PROCESSED_RESULTS)
    blends = article_blends(tables, PROCESSED_RESULTS)
    attach_singles(tables)
    publication.attach(tables, PROCESSED_RESULTS / "selections/published_article_metrics.csv")
    wang = "Wang PINN · offline"
    tables[wang] = publication.wang_test_scores(tables[wang], PROCESSED_RESULTS / "selections/wang_paper_scoring.csv")
    cnn_table, cnn_overview = peng_cnn_table(tables["Peng · online"])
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
            ("Liu PIKAN · offline", "Lei Liu · PIKAN"),
            ("Wang PINN · offline", "Wang · PINN4SOH"),
            ("Yohannes · offline · среднее ошибок", "Yohannes · среднее ошибок 10 IAW-PI-EKAN"),
            ("Yohannes · offline · ансамбль", "Yohannes · усреднённый прогноз 10 IAW-PI-EKAN"),
        ],
    }
    lines = []
    for mode, comparisons in sections.items():
        lines.extend([f"### {mode}", ""])
        if mode == "Online":
            lines.append("Скейлер использует статистику обучающих батарей. Для каждого прогноза доступна история ячейки к моменту оценки. Состав и веса ансамбля выбирались на валидации.")
        else:
            lines.append("Ретроспективная оценка допускает использование полной записи тестовой батареи. У Liu групповые минимумы доступны в разделе 7.1 авторского репозитория. Сверка с ним вынесена отдельно ниже.")
        lines.extend(["", "У ReCharge значение В рассчитано по всем валидационным циклам исследования, Т — среднее тестовых ошибок групп. Колонка «Статья» содержит опубликованный итог или среднее напечатанных результатов при совпадении всех групп. Прочерк означает отсутствие подтверждённого значения. Справочные результаты другого протокола исключены из счётчика побед.", "",
                      "| Исследование и модель авторов | Статья RMSE / MAPE | Ансамбль ReCharge RMSE / MAPE | Лучшая одиночная по валидации, RMSE / MAPE | Ансамбль лучше статьи на тесте |",
                      "|---|---:|---:|---:|---:|"])
        for name, label in comparisons:
            wins = publication.wins(tables[name], "our")
            summary = publication.summary(tables[name], overall_scores(tables[name]))
            ref, our, single = article_cells(summary, "our", "single")
            n = f"{int(tables[name].validation_rows.sum()):,}".replace(",", " ")
            lines.append(f"| {label}<br>В: {n} циклов | {ref} | {our} | {single} | {wins} |")
            if name == "Peng · online":
                lines.append(cnn_overview)
        lines.append("")
        if mode == "Online":
            lines.extend([f"Peng приводит в таблице 10 тестовую RMSE. Для каждой группы взят минимум из напечатанных результатов, для сводки — их среднее. MAPE и валидацию Peng на этих фолдах статья не приводит. Тест ReCharge охватывает {peng_cycles} циклов. Число общих тестовых циклов в локальных сравнениях с Liu и Wang — {matched_cycles}. Публичный тест изучался в ходе разработки. [Таблица 10 Peng](https://www.mdpi.com/1996-1073/19/20/4805#energies-19-04805-t010)", ""])
            lines.extend(["У Yohannes обе строки оценивают SoH текущего цикла. **До заряда** доступны семь признаков последней завершённой зарядки и история до неё. **После заряда** доступны также признаки текущей зарядки. В семи наборах авторы определили границы участка по количеству А·ч, накопленных к концу этой зарядной сессии. [Как построены входы и метки](processed_results/yohannes_chemistries/README.md#когда-можно-дать-прогноз)", ""])
        else:
            offline_liu = tables["Liu PIKAN · offline"]
            missing = offline_liu.loc[offline_liu.our_val_rmse.isna(), "group"].tolist()
            note = ("На XJTU B5 заново применили зафиксированный рецепт с профильной поправкой во внешних фолдах. "
                    "Тестовые ошибки взяты из прежнего прогона.") if not missing else (
                f"Валидация итоговой смеси отсутствует для {', '.join(missing)}. Для этой группы сохранился прогноз до последней "
                "корректировки. Общее значение В оставлено пустым.")
            lines.extend([f"{note} Одиночные модели оценены на валидации и тесте всех 11 групп. [Проверка по группам](processed_results/selections/offline_single.csv)", "",
                          "В сравнении с таблицей 2 Wang тестовые ошибки ReCharge посчитаны тем же способом, что в коде авторов. Он делит последовательность на отрезки по скачкам целевого SoH, считает ошибки внутри каждого отрезка и усредняет их с равными весами. В знаменателе MAPE при этом стоит прогноз. Для валидации ReCharge используется обычная MAPE по всем циклам. На MIT приложение S6 и архив авторов дают 0,75 / 0,67, а в таблице 2 напечатано 0,74 / 0,65. Поэтому счётчик охватывает десять остальных групп. [Таблица 2 Wang](https://www.nature.com/articles/s41467-024-48779-z/tables/2) · [Результаты сверки](processed_results/selections/wang_paper_scoring.csv)", ""])
    lines.extend(["## Метрики и ансамбли по датасетам", "", "### Bo Peng · Deployable Self-Referenced Features · online", "",
                  "**В** — ошибки по всем валидационным циклам группы вместе. В итоговой строке каждый цикл тоже имеет одинаковый вес. Для **Т** у Peng сначала считаем ошибки каждой тестовой батареи, даём батареям равный вес внутри группы и берём медиану пяти запусков. Затем усредняем тестовые ошибки групп с равными весами.", ""])
    lines.extend(["Одиночную модель выбираем по наименьшей RMSE на всех валидационных циклах группы, при равенстве — по MAPE. Проверены 24 базовые модели, пять сетей для последовательностей, восемь вариантов Liu и две CNN–Transformer. В шести группах XJTU добавлены ещё две GRU, на satellite также доступен гауссовский процесс. Всего 39–42 кандидата на группу с прогнозами на одних и тех же циклах. В отдельном разборе XJTU-3C и XJTU-satellite проверяем компоненты исходной смеси и две CNN. Жирным выделен минимум каждой метрики внутри соответствующей выборки с точностью таблицы. [Состав пула и результаты по группам](processed_results/selections/article_singles.csv) · [Разбор двух групп](processed_results/peng_cnn_stability/README.md)", ""])
    lines.extend(cnn_table)
    lines.extend(["", "**Как читать веса.** Прогноз смеси — взвешенное среднее. На трёх валидационных фолдах по батареям SLSQP подбирает веса с суммой 100%, минимизируя совместную ошибку RMSE и MAPE. Затем последовательно исключаем лишние модели, пересчитываем веса и уточняем их с шагом 1%. Состав и фильтрацию фиксируем до теста. TabM занимает два места из пяти. В строке XJTU-2C архивный ориентир включает прежнюю поправку по возрасту. Рабочие варианты оцениваются по зарядным измерениям и истории наблюдений. [Алгоритм с формулой, правилом выбора и примером](processed_results/peng_cnn_blend/README.md#как-выбираем-модели-и-веса) · [Веса и фильтры](processed_results/peng_cnn_blend/plans.json) · [Составы исходных ансамблей](BENCHMARKS.md#результаты-по-группам)", ""])
    lines.extend(online_timing(tables))
    lines.extend(["",
                  "### Другие исследования", "",
                  "В online-сверке с Liu и Wang ReCharge использует валидацию Peng по целым батареям. Тестовые ошибки пересчитаны на общих циклах каждого автора. Для Zhao и архивного Liu одиночную модель выбираем из 15 кандидатов. В их числе Ridge, HistGB, варианты Wang и KAN, а также LSTM, GRU, Transformer, KAN и PI-KAN с шириной, выбранной при предыдущем поиске на валидации. В колонке авторов у Liu, Wang и Zhao стоит «В —». В архиве отсутствуют обе метрики на тех же валидационных батареях, что у ReCharge. [Валидация 15 кандидатов на каждом разбиении](processed_results/selections/matched_single_validation.csv)", "",
                  "У Yohannes сравниваем собственные одиночные кандидаты базовой смеси. В online добавляем те же пять сетей. Ошибки считаем по всем циклам вместе. Для HNEI offline проверено окно 30–70% SoC. [Пулы одиночных моделей](processed_results/selections/article_singles.csv) · [Одиночные модели в offline-протоколах Liu и Wang](processed_results/selections/offline_single.csv) · [Таблицы статей и условия сравнения](processed_results/selections/published_article_metrics.csv)"])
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
    lines.extend(["", "</details>", "", "<details>", "<summary>Авторские репозитории и локальные повторы</summary>", "",
                  "Для проверки кода авторов мы рассчитали ошибки на совпадающих тестовых строках и, когда позволяли протоколы, на тех же валидационных батареях. У Liu в offline-строке приведены средние минимумы раздела 7.1 его репозитория. Отдельная строка Wang использует ID батарей и делит ошибку на фактический SoH. [Раздел 7.1 репозитория Liu](https://github.com/USTC-AI4EEE/PIKAN#71-results-of-regular-experiments-on-four-datasets)", "",
                  "| Повтор или репозиторий | Модель авторов, В по всем циклам | Модель авторов, Т в среднем по группам | ReCharge, Т на тех же строках |", "|---|---:|---:|---:|"])
    for name, local in tables.items():
        if name == "Yohannes · offline · среднее ошибок":
            continue
        means = overall_scores(local)
        val, test = paired_cells(means, "author")[0].split("<br>")
        our_method = "local_our" if "local_our_rmse" in means else "our"
        our_test = paired_cells(means, our_method)[0].split("<br>Т ")[1]
        label = name + " · § 7.1 репозитория" if name == "Liu PIKAN · offline" else name
        lines.append(f"| {label} | {val.removeprefix('В ')} | {test.removeprefix('Т ')} | {our_test} |")
    lines.extend(["", "[Повтор Peng на валидации](processed_results/selections/peng_author_validation.csv) · [Повтор Peng на тесте](processed_results/full_suite/peng_article_refit.csv) · [Остальные online-повторы](processed_results/online_neural_blends/comparisons.csv) · [Валидация авторских сетей](processed_results/selections/protocol_validation.csv)", "", "</details>"])
    overview = "\n".join(lines).strip()
    lines = []
    lines += ["", "### Что совпадает с протоколами статей", "",
              "| Сравнение | Что совпадает | Что учитывать при чтении метрик |",
              "|---|---|---|",
              f"| Peng, таблица 10 (online) | {len(peng)} групп, {peng.test_cells.sum()} тестовые батареи и {peng_cycles} циклов. В Pipeline B границы нормировки берутся с обучающих батарей, индекс сохранённой записи делится на 200. | Ошибку сначала считают по каждой батарее, затем усредняют по группе и берут медиану пяти запусков. Статья публикует RMSE. Локальный повтор позволяет проверить также MAPE на тех же батареях. [Таблица 10](https://www.mdpi.com/1996-1073/19/20/4805#energies-19-04805-t010) · [Локальный повтор](processed_results/full_suite/peng_article_refit.csv) |",
              f"| Liu PIKAN и Wang PINN4SOH, online | У каждого автора совпали списки батарей разработки и теста во всех {len(shared)} группах. Ошибки обеих сторон пересчитаны на {matched_cycles} общих циклах с проверкой меток SoH. | Авторские сети переобучены с seed 42 и исходной обработкой полной записи. ReCharge использует доступную к моменту оценки историю. Разница в ошибке отражает и выбор модели, и доступ к данным. [Сверка батарей, циклов и меток](processed_results/full_suite/online_authors.csv) |",
              "| Liu PIKAN (архив), online | Прогнозы отдельно сопоставлены с сохранённым чекпойнтом Liu по ключу «батарея, цикл» и значению SoH. | Чекпойнт используется для дополнительной локальной сверки. Колонка «Статья» берёт числа только из опубликованного источника, указанного при этом протоколе. [Сверка с чекпойнтом](processed_results/full_suite/matched_liu_checkpoint.csv) · [Источники таблиц](processed_results/selections/published_article_metrics.csv) |",
              "| Zhao PGKAN | ReCharge обучен отдельно на четырёх разбиениях Zhao, с теми же тестовыми батареями и номинальной ёмкостью для расчёта SoH. Ошибки пересчитаны на общих циклах. | У Zhao все батчи XJTU образуют одну группу, а батчи TJU — другую. В таблице сравниваются результаты на этих объединённых группах. [Батареи и циклы по четырём разбиениям](processed_results/author_refit/pgkan_online.csv) |",
              "| Yohannes IAW-PI-EKAN | В итоговом offline-сравнении тестовые метки совпали с архивом на восьми наборах. | В публикации усредняются ошибки десяти сетей. Ошибку усреднённого прогноза и результат онлайн-обработки до или после заряда проверили отдельно. [Сверка с архивом](processed_results/yohannes_chemistries/matched_offline.csv) · [Online-повтор](processed_results/online_neural_blends/comparisons.csv) |",
              "", f"**Пример XJTU-2C (XJTU B1).** На тех же двух тестовых ячейках Peng оценивает {example.online_rows} циклов. После сопоставления с Liu остаётся {example.shared_rows} общих циклов. У выбранных для каждого протокола моделей ReCharge RMSE составляет {number(tables['Peng · online'].set_index('group').at['XJTU-2C', 'our_rmse'])} п.п. на первом наборе строк и {number(tables['Liu PIKAN · online'].set_index('group').at['XJTU_B1', 'our_rmse'])} п.п. на втором. Внутри каждой пары обе стороны оценены на одних строках. [Результаты Peng](processed_results/peng_online_refinement/comparison.csv) · [Результаты Liu](processed_results/online_neural_blends/comparisons.csv)",
              "", "У Wang ошибки в статье приведены в таблице 2. Для отдельной проверки также подсчитано среднее ошибок десяти архивных запусков. [Таблица 2 Wang](https://www.nature.com/articles/s41467-024-48779-z/tables/2) · [Проверка по чекпойнтам](processed_results/author_refit/wang_archive.csv)"]
    lines += ["", "В таблицах В — валидация, Т — тест. После буквы приведены RMSE (п.п. SoH) / MAPE (%). Прочерк означает отсутствие подтверждённого значения для указанной выборки. У Wang на offline-тесте воспроизведено деление на сегменты по скачкам SoH и деление на прогноз в формуле MAPE. MIT исключён из счётчика побед, поскольку таблица 2 расходится с приложением S6 и авторским архивом. Веса ансамблей показаны для каждой группы. У Yohannes до заряда доступны циклы до t−1, после заряда доступен и текущий цикл t. [Конфигурации и метрики валидации](processed_results/online_neural_blends/capacity_curves.csv) · [Сверка с таблицей Wang](processed_results/selections/wang_paper_scoring.csv)"]
    lines += ["", "<details>", "<summary>Как в статьях выбирали модели и эпохи</summary>", ""]
    for study, method, url in SELECTION:
        lines.append(f"- **{study}.** {method} [Источник]({url})")
    lines += ["", "</details>"]
    for name, data in tables.items():
        lines += ["", "<details>", f"<summary>{name} — результаты по группам</summary>", ""]
        lines += dataset_table(data, blends[name], yohannes=name.startswith("Yohannes"))
        if name == "Peng · online":
            lines += ["", "Здесь указан исходный ансамбль. [Результаты до и после добавления CNN](README.md#метрики-и-ансамбли-по-датасетам)"]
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
