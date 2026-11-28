"""Build benchmark tables and figures from saved results."""

import argparse
from io import StringIO
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "processed_results"
FIGURES = ROOT / "Figures"
PAPER_SOURCE = "https://github.com/USTC-AI4EEE/PIKAN#71-results-of-regular-experiments-on-four-datasets"
INK, MUTED, GRID, TEAL, PURPLE, ORANGE = "#172b38", "#48606c", "#e2e9ec", "#007c77", "#6845ae", "#b05b1b"
TRACE_COHORTS = ("XJTU_B2", "XJTU_B6")


def load_comparison():
    scores = pd.read_csv(RESULTS / "comparison.csv")
    article = pd.read_csv(RESULTS / "published_table71.csv")
    group_keys = ["dataset", "group"]
    authors = (
        article.loc[article.model.eq("PIKAN (ours)")]
        .pivot(index=group_keys, columns="metric", values="converted_value")
        .rename(columns={"MAPE": "paper_opt_mape", "RMSE": "paper_opt_rmse"})
    )
    minima = (
        article.groupby([*group_keys, "metric"]).converted_value.min().unstack("metric")
        .rename(columns={"MAPE": "paper_min_mape", "RMSE": "paper_min_rmse"})
    )
    selected = scores.loc[scores.recipe.eq("guarded")].copy()
    prior = scores.loc[scores.recipe.eq("incumbent"), ["label", "full_rmse", "full_mape"]]
    table = selected.join(authors.join(minima), on=group_keys, validate="one_to_one").merge(
        prior.rename(columns={"full_rmse": "previous_full_rmse", "full_mape": "previous_full_mape"}),
        on="label", validate="one_to_one",
    )
    assert len(table) == 11 and table.label.is_unique
    for metric in ("rmse", "mape"):
        np.testing.assert_allclose(table[f"paper_min_{metric}"], table[f"table_{metric}"], rtol=0, atol=1e-12)
        table[f"change_{metric}_pct"] = 100 * (table[f"full_{metric}"] / table[f"previous_full_{metric}"] - 1)
    wins = (table.author_rmse < table.paper_min_rmse) & (table.author_mape < table.paper_min_mape)
    assert wins.equals(table.both_below_table)
    return table


def export_test_traces(artifacts, table):
    source = artifacts / "article_sources" / "upstream_pikan" / "Data"
    benchmark = artifacts / "pikan_table71" / "validation_upgrade"
    examples = []
    for label in TRACE_COHORTS:
        folder = benchmark / label
        metadata = pd.read_csv(folder / "test_rows_without_labels.csv")
        lock = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
        with np.load(folder / "base_predictions_without_labels.npz", allow_pickle=False) as cache:
            matrix = cache["base"]
            columns = cache["candidate_names"].tolist()
        assert len(matrix) == len(metadata)
        group = table.loc[table.label.eq(label)].iloc[0]
        recipes = {row["recipe"]: row["weights_pct"] for row in lock["subsets"]}
        for recipe, output in (("incumbent", "previous"), ("guarded", "current")):
            weights = recipes[recipe]
            assert sum(weights.values()) == 100 and set(weights).issubset(columns)
            metadata[output] = matrix @ np.array([weights.get(name, 0) / 100 for name in columns])
        metadata["measured"] = np.nan
        for cell, rows in metadata.groupby("cell", sort=False):
            raw = pd.read_csv(source / cell, usecols=["capacity"])
            metadata.loc[rows.index, "measured"] = (raw.capacity.to_numpy()[rows.cycle] / 2).astype(np.float32)
        metadata = metadata.loc[metadata.observable & metadata.measured.gt(0) & np.isfinite(metadata.measured)]
        for output, prefix in (("previous", "previous_full"), ("current", "full")):
            errors = metadata[output] - metadata.measured
            rmse = 100 * np.sqrt(errors.pow(2).groupby(metadata.cell).mean()).mean()
            mape = 100 * (errors.abs() / metadata.measured).groupby(metadata.cell).mean().mean()
            np.testing.assert_allclose([rmse, mape], [group[f"{prefix}_rmse"], group[f"{prefix}_mape"]],
                                       rtol=0, atol=1e-9)
        cell = sorted(metadata.cell.unique())[0]
        example = metadata.loc[metadata.cell.eq(cell), ["cycle", "measured", "previous", "current"]].copy()
        for key in ("measured", "previous", "current"):
            example[key] *= 100
        examples.append(example.assign(label=label, cell=Path(cell).stem))
    pd.concat(examples, ignore_index=True).to_csv(RESULTS / "test_traces.csv", index=False, float_format="%.8f")


def display(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


def title(fig, heading, detail, footer):
    fig.text(.06, .965, heading, color=INK, fontsize=21, fontweight="bold", va="top")
    fig.text(.06, .916, detail, color=MUTED, fontsize=11, va="top")
    fig.text(.06, .03, footer, color=MUTED, fontsize=9.3, va="bottom")


def metric_axis(ax, xlabel):
    ax.set_xlabel(xlabel, labelpad=12)
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)


def cohort_axis(ax, table):
    ax.set_yticks(np.arange(len(table)), table.label.str.replace("_", " "))
    ax.set_ylim(len(table) - .48, -.52)
    for index in (5.5, 8.5, 9.5):
        ax.axhline(index, color=GRID, lw=1, zorder=0)


def load_readme_comparison():
    scores = pd.read_csv(RESULTS / "neural_benchmark" / "same_features.csv")
    article = pd.read_csv(RESULTS / "published_table71.csv")
    keys = ["dataset", "group"]
    pikan = article.loc[article.model.eq("PIKAN (ours)")].pivot(
        index=keys, columns="metric", values="converted_value",
    ).rename(columns={"RMSE": "pikan_rmse", "MAPE": "pikan_mape"})
    minima = article.groupby([*keys, "metric"]).converted_value.min().unstack("metric")
    minima = minima.rename(columns={"RMSE": "paper_rmse", "MAPE": "paper_mape"})
    table = scores.join(pikan.join(minima), on=keys, validate="one_to_one")
    for metric in ("rmse", "mape"):
        np.testing.assert_allclose(table[f"paper_{metric}"], table[f"table_{metric}"], rtol=0, atol=1e-12)
    table["both_below_table"] = (
        (table.author_rmse < table.paper_rmse) & (table.author_mape < table.paper_mape)
    )
    table["group_name"] = table.label.str.replace("_", " ")
    return table


def write_readme_comparison(table):
    rows = [
        "| Группа | ReCharge | PIKAN из статьи | Минимумы статьи | Снижение ошибок, % | Обе ошибки ниже минимумов |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for row in table.itertuples():
        ours = f"{display(row.author_rmse, 4)} / {display(row.author_mape, 4)}"
        pikan = f"{display(row.pikan_rmse, 2)} / {display(row.pikan_mape, 2)}"
        minima = f"{display(row.paper_rmse, 2)} / {display(row.paper_mape, 2)}"
        gain_rmse = 100 * (1 - row.author_rmse / row.paper_rmse)
        gain_mape = 100 * (1 - row.author_mape / row.paper_mape)
        gain = f"{gain_rmse:+.1f}% / {gain_mape:+.1f}%".replace(".", ",")
        status = "Да" if row.both_below_table else "Нет"
        rows.append(f"| {row.group_name} | {ours} | {pikan} | {minima} | {gain} | {status} |")
    readme = ROOT / "README.md"
    start, end = "<!-- benchmark-table:start -->", "<!-- benchmark-table:end -->"
    before, remainder = readme.read_text(encoding="utf-8").split(start)
    _, after = remainder.split(end)
    content = "\n\n".join((f"{before}{start}", "\n".join(rows), f"{end}{after}"))
    readme.write_text(content, encoding="utf-8", newline="\n")


def readme_metric_figure(table, metric, unit):
    fig, ax = plt.subplots(figsize=(9.6, 6.6))
    fig.subplots_adjust(left=.16, right=.965, top=.79, bottom=.135)
    positions = np.arange(len(table))
    ax.set_yticks(positions, table.group_name, fontsize=11)
    ax.set_ylim(len(table) - .47, -.53)
    for gap in np.flatnonzero(table.dataset.ne(table.dataset.shift()).iloc[1:]) + .5:
        ax.axhline(gap, color=GRID, linewidth=1)

    maximum = table[[f"paper_{metric}", f"author_{metric}"]].max().max()
    for column, name, color, shift, digits in (
        (f"paper_{metric}", "Минимум таблицы 7.1", "#a1b1c6", -.18, 2),
        (f"author_{metric}", "ReCharge", TEAL, .18, 3),
    ):
        values = table[column]
        bars = ax.barh(positions + shift, values, height=.28, color=color, label=name, zorder=2)
        ax.bar_label(bars, labels=[display(v, digits) for v in values], padding=5, fontsize=9)

    ax.set_xlim(0, maximum * 1.17)
    ax.xaxis.set_major_locator(MaxNLocator(7))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    metric_axis(ax, unit)
    fig.legend(loc="upper left", bbox_to_anchor=(.046, .851), frameon=False, ncols=2, fontsize=10.5)
    title(
        fig, f"{metric.upper()} на тестовых батареях",
        "ReCharge и минимумы статьи Liu и соавторов. Меньше — лучше.",
        "Метрики рассчитаны на сопоставленных тестовых циклах по методике авторов.",
    )
    return fig


def article_figure(table):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 7.2), sharey=True)
    fig.subplots_adjust(left=.135, right=.966, top=.807, bottom=.135, wspace=.20)
    marks = (
        ("paper_min", "Минимум таблицы", "D", ORANGE, -.20, False),
        ("paper_opt", "PIKAN Opt из статьи", "o", PURPLE, 0, False),
        ("author", "ReCharge · устойчивый ансамбль", "o", TEAL, .20, True),
    )
    for ax, key, unit in zip(axes, ("rmse", "mape"), ("RMSE, п.п. SoH", "MAPE, %"), strict=True):
        cohort_axis(ax, table)
        ys = np.arange(len(table))
        for y in np.flatnonzero(table.both_below_table):
            ax.axhspan(y - .47, y + .47, color="#edf7f3", zorder=-1)
        for prefix, _, marker, color, offset, filled in marks:
            ax.scatter(table[f"{prefix}_{key}"], ys + offset, marker=marker, s=47, linewidths=1.55,
                       facecolors=color if filled else "white", edgecolors=color, zorder=3)
        upper = float(table[[f"{m[0]}_{key}" for m in marks]].max().max())
        ax.set_xlim(0, upper * 1.13)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: display(v, 2).rstrip("0").rstrip(",")))
        metric_axis(ax, unit)
    legend = [Line2D([], [], ls="", marker=m, markerfacecolor=c if f else "white", markeredgecolor=c,
                     markeredgewidth=1.5, markersize=7, label=name) for _, name, m, c, _, f in marks]
    fig.legend(handles=legend, loc="center", bbox_to_anchor=(.5, .856), ncols=3, frameon=False,
               columnspacing=2.4)
    count = int(table.both_below_table.sum())
    title(fig, "ReCharge и PIKAN на тестовых группах таблицы 7.1",
          f"Ошибки рассчитаны по схеме авторов на сопоставленных циклах. Обе метрики ниже минимумов в {count} из 11 групп.",
          "Зелёный фон отмечает группы, где обе ошибки ниже минимумов таблицы. Минимумы взяты отдельно для RMSE и MAPE.")
    return fig


def improvement_figure(table):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.8), sharey=True)
    fig.subplots_adjust(left=.136, right=.965, top=.83, bottom=.145, wspace=.20)
    lower = min(-1., float(table[["change_rmse_pct", "change_mape_pct"]].min().min()))
    upper = max(2., float(table[["change_rmse_pct", "change_mape_pct"]].max().max()))
    for ax, key in zip(axes, ("rmse", "mape"), strict=True):
        cohort_axis(ax, table)
        xs = table[f"change_{key}_pct"]
        ys = np.arange(len(table))
        colors = np.where(xs < -1e-7, TEAL, np.where(xs > 1e-7, ORANGE, "#bac8cd"))
        ax.axvline(0, color="#89a0a9", lw=1.1, zorder=1)
        ax.hlines(ys, 0, xs, lw=2.8, colors=colors, zorder=2)
        ax.scatter(xs, ys, c=colors, s=37, zorder=3)
        ax.set_xlim(lower * 1.25, upper * 1.5)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: display(v, 0)))
        for y, value in enumerate(xs):
            if abs(value) >= 1e-7:
                digits = 2 if abs(value) < 1 else 1
                ax.annotate(f"{display(value, digits)}%", (value, y), xytext=(-8 if value < 0 else 8, 0),
                            textcoords="offset points", ha="right" if value < 0 else "left", va="center",
                            color=INK, fontsize=9, annotation_clip=False)
        metric_axis(ax, f"Изменение {key.upper()}, %")
    change = table[["change_rmse_pct", "change_mape_pct"]]
    improved = int(change.lt(-1e-7).all(axis=1).sum())
    equal = int(change.abs().le(1e-7).all(axis=1).sum())
    title(fig, "Эффект нового ансамбля на всех тестовых циклах",
          "Относительное изменение ошибки против прежнего ансамбля. Значения левее нуля соответствуют снижению ошибки.",
          f"Групп с улучшением обеих метрик — {improved}. Групп с совпадающими метриками — {equal}.")
    return fig


def traces_figure(traces):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.1), sharex="col", sharey="row", height_ratios=[3, 1.25])
    fig.subplots_adjust(left=.095, right=.968, top=.780, bottom=.145, wspace=.18, hspace=.17)
    styles = (("measured", "Измеренный SoH", INK, "-", 2.0),
              ("previous", "Прежний ансамбль", ORANGE, "--", 1.4),
              ("current", "Новый ансамбль", TEAL, "-", 1.6))
    for column, label in enumerate(TRACE_COHORTS):
        block = traces.loc[traces.label.eq(label)]
        ax, residual = axes[:, column]
        ax.set_title(f"{label.replace('_', ' ')} · {block.cell.iloc[0]}", loc="left", fontsize=11.5, fontweight="bold", pad=9)
        for key, _, color, pattern, width in styles:
            z = 3 if key == "previous" else 2
            ax.plot(block.cycle, block[key], color=color, lw=width, ls=pattern, zorder=z)
            if key != "measured":
                residual.plot(block.cycle, block[key] - block.measured, color=color, lw=1.25, ls=pattern, zorder=z)
        residual.axhline(0, color="#89a0a9", lw=.9)
        residual.set_xlabel("Номер цикла")
        for pane in (ax, residual):
            pane.grid(axis="y", color=GRID, lw=.8)
            pane.spines[["top", "right", "left"]].set_visible(False)
            pane.spines["bottom"].set_color(GRID)
            pane.tick_params(length=0)
            pane.yaxis.set_major_formatter(FuncFormatter(lambda v, _: display(v, 1).rstrip("0").rstrip(",")))
    axes[0, 0].set_ylabel("SoH, %")
    axes[1, 0].set_ylabel("Ошибка, п.п.")
    legend = [Line2D([], [], color=c, lw=w, ls=s, label=name) for _, name, c, s, w in styles]
    fig.legend(handles=legend, loc="center", bbox_to_anchor=(.5, .855), ncols=3, frameon=False)
    title(fig, "Как ансамбль отслеживает деградацию",
          "Одна тестовая ячейка на группу. В нижних панелях показана разность между оценкой модели и измерением.",
          "Для каждой группы показан первый файл тестовой батареи по имени. Метрики в сводной таблице учитывают все батареи.")
    return fig


def write_report(table):
    def pair(row, prefix):
        return f"{display(row[f'{prefix}_rmse'])} / {display(row[f'{prefix}_mape'])}"

    rows = [
        "# ReCharge и PIKAN. Сравнение на 11 тестовых группах",
        "",
        "Во всех таблицах первая метрика — RMSE в п.п. SoH, вторая — MAPE в %.",
        "Состав нового ансамбля выбран по валидации с проверкой устойчивости весов.",
        "",
        "## Сравнение с таблицей 7.1",
        "",
        f"Ошибки ReCharge рассчитаны на сопоставленных тестовых циклах по методике авторов. "
        f"Источник ориентиров — [таблица авторов]({PAPER_SOURCE}).",
        "",
        "| Группа | ReCharge | PIKAN Opt из статьи | Минимумы таблицы | Победа по обеим |",
        "|---|---:|---:|---:|:---:|",
    ]
    for row in table.to_dict("records"):
        mark = "Да" if row["both_below_table"] else "—"
        rows.append(f"| {row['label'].replace('_', ' ')} | {pair(row, 'author')} | "
                    f"{pair(row, 'paper_opt')} | {pair(row, 'paper_min')} | {mark} |")
    rows.extend([
        "",
        f"Обе метрики ниже опубликованных минимумов в **{int(table.both_below_table.sum())} из 11 групп**. "
        "Минимумы берутся отдельно по каждой метрике. В авторском расчёте MAPE используется прогноз в знаменателе.",
        "",
        "![Метрики на сопоставленных тестовых циклах](../Figures/table71_comparison.png)",
        "",
        "## Прежний и новый ансамбли на всех тестовых циклах",
        "",
        "Метрики усреднены по батареям. Для MAPE в знаменателе используется измеренный SoH.",
        "",
        "| Группа | Прежний ансамбль | Новый ансамбль | Батарей | Циклов |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in table.to_dict("records"):
        rows.append(f"| {row['label'].replace('_', ' ')} | {pair(row, 'previous_full')} | "
                    f"{pair(row, 'full')} | {row['test_cells']} | {row['full_rows']} |")
    rows.extend([
        "",
        "![Изменение ошибок по всем тестовым циклам](../Figures/test_error_change.png)",
        "",
        "![Оценки SoH и измерения на двух тестовых батареях](../Figures/test_soh_traces.png)",
        "",
        "[Сводная таблица CSV](benchmark_table71.csv) · [Данные для графиков SoH](test_traces.csv)",
    ])
    (RESULTS / "benchmark_table71.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--traces-from", type=Path, help="Regenerate test traces from a local artifacts directory.")
    mode.add_argument("--readme", action="store_true", help="Refresh the README table and figures for all 11 groups.")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.3, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                         "axes.titlecolor": INK, "svg.hashsalt": "recharge-soh"})
    FIGURES.mkdir(exist_ok=True)
    if args.readme:
        table = load_readme_comparison()
        write_readme_comparison(table)
        for metric, unit in (("rmse", "RMSE, п.п. SoH"), ("mape", "MAPE, %")):
            figure = readme_metric_figure(table, metric, unit)
            figure.savefig(FIGURES / f"readme_{metric}.png", dpi=150, facecolor="white")
            plt.close(figure)
        return

    table = load_comparison()
    if args.traces_from is not None:
        export_test_traces(args.traces_from, table)
    traces = pd.read_csv(RESULTS / "test_traces.csv")
    assert set(traces.label) == set(TRACE_COHORTS) and np.isfinite(traces[["measured", "previous", "current"]]).all().all()
    columns = ["label", "test_cells", "matched_rows", "full_rows", "author_rmse", "author_mape",
               "paper_opt_rmse", "paper_opt_mape", "paper_min_rmse", "paper_min_mape", "both_below_table",
               "previous_full_rmse", "previous_full_mape", "full_rmse", "full_mape", "change_rmse_pct", "change_mape_pct"]
    table[columns].to_csv(RESULTS / "benchmark_table71.csv", index=False, float_format="%.9f")
    write_report(table)
    for name, figure in (("table71_comparison", article_figure(table)),
                         ("test_error_change", improvement_figure(table)), ("test_soh_traces", traces_figure(traces))):
        figure.savefig(FIGURES / f"{name}.png", dpi=230, facecolor="white")
        vector = StringIO()
        figure.savefig(vector, format="svg", metadata={"Date": None})
        svg = "\n".join(line.rstrip() for line in vector.getvalue().splitlines()) + "\n"
        (FIGURES / f"{name}.svg").write_text(svg, encoding="utf-8", newline="\n")
        plt.close(figure)
    print(table[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
