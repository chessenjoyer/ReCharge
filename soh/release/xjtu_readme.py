"""Publish the pooled XJTU comparison from the released validation and test scores."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple


class HeldoutRow(NamedTuple):
    group: str
    cells: int
    cycles: int
    previous_rmse: float
    previous_mape: float
    selected_rmse: float
    selected_mape: float


def _read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _roster(repo):
    return json.loads((repo / "experiments/xjtu_pooled/results/plan.json").read_bytes())["batteries"]


def _groups(rows, groups):
    by_group = {row["group"]: row for row in rows}
    if set(by_group) != set(groups) or len(rows) != len(groups):
        raise ValueError("Expected one XJTU result per regime")
    return by_group


def _pair(row, prefix=""):
    pair = tuple(float(row[prefix + key]) for key in ("rmse_pp", "mape_pct"))
    if not all(math.isfinite(value) and value >= 0 for value in pair):
        raise ValueError(f"Invalid XJTU metrics: {pair}")
    return pair


def _mean_pairs(pairs):
    return tuple(map(mean, zip(*pairs)))


def heldout_rows(repo: Path) -> list[HeldoutRow]:
    directory = repo / "experiments/xjtu_capacity/results"
    roster = _roster(repo)
    if len(roster) != 6:
        raise ValueError("Expected six XJTU regimes in the split")
    comparison = _groups(_read(directory / "heldout_comparison.csv"), roster)
    seed_rows = _read(directory / "heldout_by_seed.csv")
    if len(seed_rows) != len(roster) * 5:
        raise ValueError("Expected five runs for each XJTU regime")
    rows = []
    for group, split in roster.items():
        row = comparison[group]
        runs = [r for r in seed_rows if r["group"] == group]
        cells, cycles = int(row["cells"]), int(row["cycles"])
        if (cells != len(split["test"]) or cycles < cells or cells < 1
                or {r["seed"] for r in runs} != set("01234")
                or any((int(r["cells"]), int(r["cycles"])) != (cells, cycles) for r in runs)):
            raise ValueError(f"Inconsistent test coverage for {group}")
        values = (*_pair(row, "previous_"), *_pair(row, "selected_"))
        scores = [(*_pair(r, "previous_"), *_pair(r, "selected_")) for r in runs]
        if not all(math.isclose(v, median(col), abs_tol=1e-12) for v, col in zip(values, zip(*scores))):
            raise ValueError(f"Test metrics differ from the median of five runs for {group}")
        rows.append(HeldoutRow(group, cells, cycles, *values))
    average = HeldoutRow("Среднее", sum(r.cells for r in rows), sum(r.cycles for r in rows),
                         *map(mean, zip(*(r[3:] for r in rows))))
    return [*rows, average]


def format_number(value, digits=4):
    return f"{value:.{digits}f}".replace(".", ",")


def _count(value):
    return f"{value:,}".replace(",", " ")


def _display(pair):
    return " / ".join(map(format_number, pair))


def _highlight(pair, best):
    if pair == best:
        return f"**{_display(pair)}**"
    return " / ".join(f"**{format_number(v)}**" if v == target else format_number(v)
                      for v, target in zip(pair, best))


def _gain(old, new, digits=1):
    return (format_number(100 * (1 - new / old), digits) + "%").replace("-", "−") if old else "—"


def _wins(before, after):
    return all(a < b for a, b in zip(after, before))


def _findings(rows):
    wins = sum(_wins(r[3:5], r[5:]) for r in rows)
    losses = [r.group.removeprefix("XJTU-") for r in rows if _wins(r[5:], r[3:5])]
    note = f"Обе ошибки снизились в {wins} из {len(rows)} режимов."
    if losses:
        note += " В режимах " + " и ".join(losses) + " обе ошибки ниже у прежнего ансамбля."
    return note


def update_block(path, marker, body, check):
    text = path.read_text(encoding="utf-8")
    start, end = f"<!-- {marker}:start -->", f"<!-- {marker}:end -->"
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"Missing or duplicated {marker} markers in {path}")
    before, rest = text.split(start)
    existing, after = rest.split(end)
    block = "\n\n" + body + "\n\n"
    if existing != block:
        if check:
            raise ValueError(f"{path}: {marker} differs from the released metrics")
        path.write_text(before + start + block + end + after, encoding="utf-8", newline="\n")


def _same_scores(left, right):
    return all(math.isclose(x, y, abs_tol=1e-12) for x, y in zip(left, right, strict=True))


def _training_summary(repo, rows, selection):
    roster = _roster(repo)
    separate = _groups([r for r in _read(repo / "processed_results/peng_online_selection/comparison.csv")
                        if r["group"].startswith("XJTU-")], roster)
    pooled = _groups(_read(repo / "experiments/xjtu_capacity/results/selected_by_group.csv"), roster)
    previous = _groups(_read(repo / "experiments/xjtu_pooled_physics/results/comparison.csv"), roster)
    results = []
    for row in rows:
        group = row.group
        reference = separate[group]
        if int(pooled[group]["cells_total"]) != len(roster[group]["development"]):
            raise ValueError(f"Inconsistent validation coverage for {group}")
        old_test = _pair(reference, "test_selected_")
        if not (_same_scores(_pair(previous[group], "release_"), old_test)
                and _same_scores(_pair(previous[group], "shared_"), row[3:5])):
            raise ValueError(f"Inconsistent XJTU test results for {group}")
        results.append((_pair(reference, "val_selected_"), _pair(pooled[group], "selected_"),
                        old_test, row[5:]))
    averages = tuple(map(_mean_pairs, zip(*results)))
    if not _same_scores(_pair(selection["selected"]), averages[1]):
        raise ValueError("Incorrect mean XJTU validation metrics")

    wins = sum(_wins(old, new) for _, _, old, new in results)
    gains = tuple(_gain(old, new) for old, new in zip(*averages[2:]))
    lines = [
        f"На {sum(r.cells for r in rows)} тестовых ячейках ({_count(sum(r.cycles for r in rows))} циклов) "
        f"общий ансамбль после подбора конфигураций снизил среднюю RMSE на **{gains[0]}**, "
        f"а MAPE на **{gains[1]}** относительно раздельных ансамблей. "
        f"Обе ошибки снизились в {wins} из {len(rows)} режимов.",
        "",
        "| Режим (ячеек в тесте) | Валидация, раздельный | Валидация, общий | Тест, раздельный | Тест, общий | Снижение на тесте, RMSE / MAPE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = [f"{r.group.removeprefix('XJTU-')} ({r.cells})" for r in rows]
    for label, (val_sep, val_shared, old, new) in zip([*labels, "**Среднее**"], [*results, averages]):
        columns = []
        for pair in [(val_sep, val_shared), (old, new)]:
            best = tuple(map(min, zip(*pair)))
            columns.extend(_highlight(score, best) for score in pair)
        changes = " / ".join(_gain(x, y) for x, y in zip(old, new))
        lines.append(f"| {label} | {' | '.join(columns)} | {changes} |")
    return "\n".join(lines)


def _selection_summary(repo, selection):
    weights = selection["weights"]
    names = {"tabpfn": "TabPFN", "mlp": "MLP", "wang_pinn4soh": "Wang PINN4SOH",
             "filter_catboost": "CatBoost", "rbf_trend": "RBF"}
    original = json.loads((repo / "experiments/xjtu_pooled_physics/results/weights.json").read_bytes())["groups"]
    roster = _roster(repo)
    if (weights.keys() != names.keys() or not math.isclose(sum(weights.values()), 1)
            or any(w <= 0 for w in weights.values()) or selection["external_test_scored"]
            or selection["cells"] != sum(len(split["development"]) for split in roster.values())
            or any(original[g]["shared"] != weights for g in roster)):
        raise ValueError("Invalid shared ensemble or weights differ from the validation recipe")
    components = ", ".join(f"{name} {weights[key]:.0%}" for key, name in names.items())
    tagged = sum(w for key, w in weights.items() if key != "wang_pinn4soh")
    return (
        f"**Состав общего ансамбля.** {components}. На {selection['cells']} ячейках разработки проверили "
        f"{selection['n_models']} моделей и ещё {selection['n_alternatives']} вариант их настройки. "
        f"После выбора весов сравнили {selection['combinations']} сочетания настроек пяти компонентов. "
        "Веса и настройки выбрали только по валидации. "
        "[Состав и параметры](experiments/xjtu_capacity/results/selection.json) · "
        "[Оценки по режимам](experiments/xjtu_capacity/results/selected_by_group.csv) · "
        "[Тест до и после настройки](experiments/xjtu_capacity/README.md#сравнение-на-13-тестовых-батареях)\n\n"
        f"**Когда режим неизвестен.** TabPFN, MLP, CatBoost и RBF ({tagged:.0%} веса) получают шесть "
        "бинарных индикаторов режима (one-hot). Для выбора раздельного ансамбля тоже нужен режим. "
        "Обе схемы требуют этой информации при прогнозе. "
        "[Отдельный эксперимент без метки режима](experiments/xjtu_online/README.md)."
    )


def _study_results(repo):
    root = repo / "experiments"
    wang = _read(root / "xjtu_wang_loss_ablation/results/summary.csv")
    transfer = _read(root / "xjtu_unseen_regime/results/matched_control_mode.csv")
    charge = root / "xjtu_partial_charge/results"
    scores, coverage = _read(charge / "metrics.csv"), _read(charge / "coverage.csv")

    def one(rows, **filters):
        matches = [row for row in rows if all(row[k] == v for k, v in filters.items())]
        if len(matches) != 1:
            raise ValueError(f"Expected one XJTU result for {filters}, found {len(matches)}")
        return matches[0]

    def wang_oof(variant):
        return _display(_pair(one(wang, stage="oof", endpoint="wang", variant=variant)))

    matched = one(transfer, group="macro")
    seen, unseen = (_display(_pair(matched, prefix)) for prefix in ("seen_", "unseen_"))
    lines = [
        f"**Физические ограничения Wang PINN4SOH.** При перекрёстной проверке на 42 батареях в трёх разбиениях "
        f"отдельная сеть дала RMSE / MAPE {wang_oof('data')} при обучении только по меткам SoH, "
        f"{wang_oof('dynamics')} после добавления невязки динамики и **{wang_oof('both')}** с обоими штрафами. "
        "При усреднении у каждой батареи одинаковый вес. После 30 и после 60 эпох у отдельной сети с обоими штрафами ошибка была ниже. "
        "У ансамбля с долей Wang 14% выигрыш на 30-й эпохе сменился небольшим ростом ошибки на 60-й. "
        "[Контроль по эпохам и повторы на 13 ранее изученных тестовых батареях](experiments/xjtu_wang_loss_ablation/README.md)",
        "",
        f"**Перенос на новый режим зарядки и разрядки.** На тех же 42 батареях ошибки CatBoost составили "
        f"**{seen}**, когда в обучении были другие батареи того же режима, и {unseen} при полном исключении режима. "
        "В каждой паре моделей совпадали циклы для проверки, число обучающих батарей и seed (0). При усреднении все шесть режимов имели равный вес. "
        "Наибольший рост RMSE наблюдался в RW и 2C, в R3 она снизилась. Официальные 13 тестовых батарей в этом опыте не участвовали. "
        "[Разбиения, график и проверка переноса](experiments/xjtu_unseen_regime/README.md)",
        "",
        "**Оценка SoH по началу зарядки.** Для каждого окна CatBoost получает признаки, рассчитанные по току, напряжению и времени с начала зарядки. "
        "На валидации использованы 17 558 циклов 42 батарей, на тесте — одни и те же 5 585 циклов 13 батарей. "
        "Сначала ошибку считали внутри батареи, затем усредняли по батареям. Время в таблице — медиана по тестовым циклам.",
        "",
        "| Наблюдаемый заряд | Время на тесте, мин | Валидация, RMSE / MAPE | Тест, RMSE / MAPE |",
        "|---|---:|---:|---:|",
    ]
    for window, label in [("q10", "0,10 А·ч"), ("q25", "0,25 А·ч"), ("q50", "0,50 А·ч"), ("full", "Вся стадия заряда")]:
        common = dict(regime="ALL", window=window)
        time_row = one(coverage, **common, scope="common", split="test")
        minutes = format_number(float(time_row["time_median_s"]) / 60, digits=2)
        pairs = []
        for split in ("development_oof", "test"):
            row = one(scores, **common, cohort="common", model="CatBoost", split=split)
            pairs.append(_display(_pair(row, "macro_")))
        lines.append(f"| {label} | {minutes} | {pairs[0]} | {pairs[1]} |")
    return "\n".join(lines)


def update_xjtu_readmes(repo, check):
    *rows, avg = heldout_rows(repo)
    selection = json.loads((repo / "experiments/xjtu_capacity/results/selection.json").read_bytes())
    root = repo / "README.md"
    summary = _training_summary(repo, rows, selection)
    overview = _selection_summary(repo, selection)
    update_block(root, "xjtu-studies", _study_results(repo), check)
    update_block(root, "xjtu-training", summary, check)
    update_block(root, "xjtu-capacity", overview, check)
    lines = [f"На {_count(avg.cycles)} тестовых циклах снижение средней RMSE составило **{_gain(avg.previous_rmse, avg.selected_rmse, 2)}**, "
             f"MAPE — **{_gain(avg.previous_mape, avg.selected_mape, 2)}** относительно прежнего общего ансамбля. {_findings(rows)} "
             "Веса и версии компонентов зафиксированы по валидации в [коммите до этого теста](https://github.com/chessenjoyer/ReCharge/blob/369c9c2/experiments/xjtu_capacity/results/selection.json).",
             "", "| Режим XJTU | Тестовых батарей | Циклов | Прежний ансамбль, тест RMSE / MAPE | Новый ансамбль, тест RMSE / MAPE |",
             "|---|---:|---:|---:|---:|"]
    for r in [*rows, avg]:
        old, new = r[3:5], r[5:]
        best = tuple(map(min, zip(old, new)))
        label = r.group.removeprefix("XJTU-") if r is not avg else "**Среднее шести режимов**"
        lines.append(f"| {label} | {r.cells} | {_count(r.cycles)} | {_highlight(old, best)} | {_highlight(new, best)} |")
    update_block(repo / "experiments/xjtu_capacity/README.md", "xjtu-heldout", "\n".join(lines), check)
