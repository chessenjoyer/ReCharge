"""Observed SoH and predictions on the two CX2 cells. Grouping is only for plotting."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401

from soh.online.selection import combine
from .fit import read
from .lock import locked
from .score import read_predictions
from .source import ROOT, TEST


def plot(folder, path):
    config = locked(folder)
    pred = read_predictions(folder)
    pred["network"] = combine(pred, config["weights"])
    paired = pred.join(read(folder / "test_targets.csv.gz"), on=["cell", "row"], how="inner")
    series = [("target", "Измерение", "#242d35"), ("direct_catboost", "CatBoost", "#aa4c2b"),
              ("network", "BalanceNetwork", "#087a78")]
    with plt.style.context(["science", "no-latex"]):
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), sharey=True)
        for ax, cell in zip(axes, TEST, strict=True):
            part = paired[paired.cell == cell]
            block = part.groupby("order")[[s[0] for s in series]].median()
            for field, name, color in series:
                ax.plot(block.index, 100*block[field], color=color, label=name,
                        linewidth=2.3 if field == "target" else 1.1,
                        alpha=.65 if field == "target" else .93)
            ax.set_xlabel("Порядковый номер зарядки")
            ax.set_title(cell.replace("_", " "), pad=10)
            ax.grid(axis="y", alpha=.23)
            ax.set_xlim(0, 2000)
            ax.set_xticks(range(0, 2001, 500))
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(which="both", right=False, top=False)
        axes[0].set_ylabel("SoH, % номинальной ёмкости")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
        fig.subplots_adjust(left=.085, bottom=.26, top=.88, right=.97, wspace=.08)
        fig.savefig(path, dpi=182, bbox_inches="tight", facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    plot(ROOT / "results", ROOT / "results/cx2.png")
