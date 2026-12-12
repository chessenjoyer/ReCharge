"""Plot the paired ensemble differences from intervals.csv for the repository README."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import scienceplots  # Registers the SciencePlots styles.

ROOT = Path(__file__).resolve().parent
COHORTS = {
    "XJTU": ("XJTU, all", 13),
    "direct": ("XJTU, measured", 7),
    "reconstructed": ("XJTU, reconstructed", 6),
    "CS2": ("CALCE CS2", 4),
}
PANELS = {"rmse_pp": "Change in RMSE", "mape_pct": "Change in MAPE"}
INK = "#172635"
MUTED = "#445968"
BLUE = "#195d88"
ORANGE = "#ad4915"


def paired_intervals():
    results = pd.read_csv(ROOT / "intervals.csv")
    pairs = results.loc[results.model == "H-B"].set_index(["metric", "scope"], verify_integrity=True)
    expected = pd.MultiIndex.from_product([list(PANELS), list(COHORTS)])
    if set(pairs.index) != set(expected) or not pairs.estimate.between(pairs.low, pairs.high).all():
        raise ValueError("Expected one H-B estimate and interval per cohort and metric")
    return pairs


def draw_panel(ax, rows, title):
    ax.set_xlim(-0.055, 0.030)
    ax.set_ylim(len(COHORTS) - 0.5, -0.5)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#8ba0ac")
    ax.set_yticks([])
    ax.minorticks_off()
    ax.set_xticks([-0.04, -0.02, 0, 0.02], ["−0.04", "−0.02", "0", "+0.02"])
    ax.tick_params(axis="x", top=False, direction="out", colors=MUTED, labelsize=10, pad=5)
    ax.grid(axis="x", color="#dde5ea", linewidth=0.65)
    ax.axvline(0, color=INK, linewidth=1.1)
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=11)

    for y, scope in enumerate(COHORTS):
        row = rows.loc[scope]
        color = BLUE if row.estimate < 0 else ORANGE
        ax.plot([row.low, row.high], [y, y], color=color, lw=1.8, marker="|", ms=8, mew=1.3)
        ax.plot(row.estimate, y, "o", ms=7.8, color=color, mec="white", mew=0.9)
        ax.text(1.34, y, f"{row.estimate:+.4f}".replace("-", "−"), transform=ax.get_yaxis_transform(),
                ha="right", va="center", color=color, fontsize=10.6)


def main():
    intervals = paired_intervals()
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "font.size": 11, "savefig.bbox": None})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), facecolor="white")
    fig.subplots_adjust(left=0.276, right=0.9, top=0.710, bottom=0.218, wspace=0.48)
    for ax, (metric, title) in zip(axes, PANELS.items()):
        draw_panel(ax, intervals.loc[metric], title)

    fig.text(0.02, 0.897, "Change in error, H − B", fontsize=15, fontweight="bold")
    fig.text(0.987, 0.899, "Negative values favor H", fontsize=11, color=MUTED, ha="right")
    fig.text(0.02, 0.825, "H is the extended ensemble. B combines two tree models.", fontsize=10.4, color=MUTED)
    for x, label, align in [(0.02, "Cohort", "left"), (0.238, "Cells", "center")]:
        fig.text(x, 0.745, label, ha=align, fontsize=11.5, fontweight="bold")
    pos = axes[0].get_position()
    for y, (label, count) in enumerate(COHORTS.values()):
        height = pos.y1 - (y + 0.5) * pos.height / len(COHORTS)
        fig.text(0.02, height, label, va="center")
        fig.text(0.238, height, str(count), ha="center", va="center", color=MUTED)

    fig.text(0.02, 0.052, "Differences in percentage points. Bars show 95% paired bootstrap intervals "
             "from resampling whole cells within regimes.", color=MUTED, fontsize=10.2)
    fig.savefig(ROOT / "paired.png", dpi=180, bbox_inches=None)
    plt.close(fig)


if __name__ == "__main__":
    main()
