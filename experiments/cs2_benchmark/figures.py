"""Plot the external CALCE errors from the checked summary tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401

from .design import ROOT

RESULTS = ROOT / "results"
INK, TEAL, RED = "#183956", "#007968", "#b24515"
MODELS = {"recharge": "Два CatBoost", "expanded": "Основной ансамбль",
          "expanded_with_pair_nets": "Поиск с парными сетями"}


def comparison():
    frame = pd.read_csv(RESULTS / "by_cell.csv")
    figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.18), sharey=True)
    for ax, metric, xlabel in zip(axes, ["rmse_pp", "mape_pct"], ["RMSE, п.п.", "MAPE, %"]):
        scores = frame.pivot(index="held", columns="model", values=metric)
        pos = np.arange(len(scores))[::-1]
        for offset, model, color, marker in zip([.18, 0, -.18], MODELS, [INK, TEAL, RED], ["s", "o", "^"]):
            ax.scatter(scores[model], pos + offset, c=color, marker=marker, s=33, label=MODELS[model])
        ax.set_yticks(pos, scores.index)
        ax.set_ylim(-.45, 3.45)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color=".86", lw=.65)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2f}".replace(".", ",")))
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, loc="upper center", ncol=3, fontsize=9)
    figure.subplots_adjust(top=.82, bottom=.20, left=.10, right=.985, wspace=.10)
    figure.savefig(RESULTS / "comparison.png", dpi=210)
    plt.close(figure)


def gaps():
    frame = pd.read_csv(RESULTS / "gaps.csv").groupby("held").median()
    figure, ax = plt.subplots(figsize=(8, 2.85))
    pos = np.arange(len(frame))[::-1]
    for key, offset, color, label in [
        ("mae_other_pp", -.17, INK, "Остальные измерения"),
        ("mae_gap_pp", .17, RED, "Первое измерение после пропуска"),
    ]:
        bars = ax.barh(pos+offset, frame[key], height=.29, color=color, label=label)
        ax.bar_label(bars, [f"{v:.2f}".replace(".", ",") for v in frame[key]], padding=4, fontsize=9)
    ax.set_yticks(pos, frame.index)
    ax.set_xlim(0, 4.7)
    ax.set_xlabel("Средняя абсолютная ошибка SoH, п.п.")
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, .99), frameon=False, fontsize=9)
    figure.subplots_adjust(left=.11, right=.99, top=.85, bottom=.22)
    figure.savefig(RESULTS / "gaps.png", dpi=210)
    plt.close(figure)


if __name__ == "__main__":
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.right": False,
                         "axes.spines.top": False, "xtick.top": False, "ytick.right": False,
                         "ytick.left": False, "ytick.minor.visible": False,
                         "axes.labelcolor": INK, "text.color": INK})
    comparison()
    gaps()
