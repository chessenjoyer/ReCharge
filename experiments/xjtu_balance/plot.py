"""Plot the two input settings separately from the publication comparison."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401

from experiments.xjtu_balance.compare import OUT, BOOST, apply_plan, load, predictions


def draw():
    plans = json.loads((OUT / "weights.json").read_bytes())
    plans["shape"] = json.loads((OUT / "shape.json").read_bytes())
    estimates = predictions(False)
    series = apply_plan(estimates, plans)
    y = load(BOOST / "test.csv.gz").target.xs("XJTU-satellite")
    cell = y.index.get_level_values("cell")[0]
    target = y.xs(cell) * 100
    lines = [frame.xs(("XJTU-satellite", cell)) for frame in series.values()]
    shape = np.median([f["shape"] for f in lines], axis=0) * 100
    counted = (lines[0].counted * 100).where(estimates.xs(("XJTU-satellite", cell)).trace_available == 1)
    results = pd.read_csv(OUT / "comparison.csv", index_col=0).drop(index="macro")
    blue, green, ink = "#2D5C9B", "#008474", "#152943"
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
                         "axes.labelcolor": ink, "axes.edgecolor": "#ABB6C2", "axes.spines.top": False,
                         "axes.spines.right": False, "xtick.top": False, "ytick.right": False})
    fig = plt.figure(figsize=(11, 4.6))
    grid = fig.add_gridspec(2, 2, width_ratios=(1.34, 1), height_ratios=(1.25, 1), hspace=.36, wspace=.37)
    top = fig.add_subplot(grid[0, 0])
    bottom = fig.add_subplot(grid[1, 0], sharex=top)
    bars = fig.add_subplot(grid[:, 1])
    top.set_title("Оценка SoH одной ячейки", loc="left", fontweight="bold", pad=15)
    top.plot(target.index, target, color=ink, lw=1.6, label="Эталон Wang")
    top.plot(target.index, shape, color=green, lw=1.1, label="Модель")
    top.legend(ncol=2, loc="lower left", fontsize=9)
    top.set_ylabel("SoH, %")
    top.tick_params(labelbottom=False)
    bottom.scatter(target.index, counted, s=4, c=blue, alpha=.55, linewidth=0)
    bottom.set_ylabel("Принято заряда,\n% номинала")
    bottom.set_xlabel("Номер записи")
    for ax in (top, bottom):
        ax.grid(axis="y", alpha=.28)
        ax.margins(x=.01)
    labels = results.index.str.replace("XJTU-", "", regex=False)
    iy = np.arange(len(labels))
    bars.set_title("Ошибка по режимам", loc="left", fontweight="bold", pad=15)
    for sign, col, color, label in [(-1, "wang16", blue, "16 признаков"),
                                     (1, "shape", green, "С кривой заряда")]:
        values = results[col + "_rmse_pp"]
        pos = iy + sign * .17
        bars.barh(pos, values, height=.28, color=color, label=label)
        for v, yy in zip(values, pos):
            bars.text(v + .024, yy, f"{v:.3f}".replace(".", ","), va="center", fontsize=8.5)
    bars.set_yticks(iy, labels)
    bars.set_ylim(len(labels)-.45, -.6)
    bars.set_xlim(0, 1.27)
    bars.set_xlabel("RMSE, п.п. SoH")
    bars.tick_params(axis="y", which="both", length=0, pad=6)
    bars.legend(ncol=2, loc="upper left", bbox_to_anchor=(-.04, -.12), fontsize=9)
    fig.subplots_adjust(left=.085, bottom=.185, top=.88, right=.985)
    fig.text(.085, .03, f"XJTU  /  {cell}  /  медиана пяти прогнозов по каждой записи", fontsize=8, color="#516678")
    fig.savefig(OUT / "comparison.png", dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw()
