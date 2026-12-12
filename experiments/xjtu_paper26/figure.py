"""Plot validation checkpoints. Input files contain only development errors."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd
import scienceplots  # noqa: F401

ROOT = Path(__file__).parent / "results"
LINES = [
    ("liang", "CCT-Net", "#00796C", "o"),
    ("plain", "CNN–Transformer", "#9E4A1A", "s"),
    ("zhang", "SE-CNN-LSTM", "#184A80", "D"),
]


def plot():
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "axes.grid": True, "grid.alpha": .24, "axes.linewidth": .8,
                         "xtick.top": False, "ytick.right": False,
                         "xtick.minor.visible": False, "ytick.minor.visible": False,
                         "xtick.direction": "out", "ytick.direction": "out"})
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2))
    for model, label, color, symbol in LINES:
        curve = pd.read_csv(ROOT / model / "epochs.csv")
        low = curve.loc[curve.rmse_pp.idxmin()]
        for ax, metric in zip(axes, ["rmse_pp", "mape_pct"]):
            ax.plot(curve.epoch, curve[metric], color=color, linewidth=1.6, label=label)
            ax.scatter(low.epoch, low[metric], marker=symbol, s=47, color=color, zorder=4)
    for ax, label in zip(axes, ["RMSE, п.п. SoH", "MAPE, %"]):
        ax.set_title(label, fontsize=11)
        ax.set_xticks([10, 50, 100, 150, 200])
        ax.set_xlabel("Эпоха")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               ncols=3, bbox_to_anchor=(.5, .99), frameon=False)
    fig.subplots_adjust(wspace=.24)
    fig.savefig(ROOT / "validation.png", bbox_inches="tight", dpi=180, pad_inches=.08)
    plt.close(fig)


if __name__ == "__main__":
    plot()
