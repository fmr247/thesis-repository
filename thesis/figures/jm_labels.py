"""Draw the thesis illustration of in-sample jump model labels.

Writes jm_labels.pdf (LargeCap, Financials, Energy; thesis Figure 5.2), and the same labels for
all assets in two figures: jm_labels_sectors.pdf (the 10 sectors; Figure E.1) and
jm_labels_other.pdf (the 12 other assets, LargeCap first; Figure E.2).

Run from the project root with `python thesis/figures/jm_labels.py`.
Uses the saved fits from `1_Identification/01_regimes.ipynb`.
"""

import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import config  # noqa: E402
from src.data import load_processed  # noqa: E402
from src.regimes import load_labels, training_window  # noqa: E402


OUTPUT = Path(__file__).resolve().parent
ASSETS = [config.BENCHMARK, "Financials", "Energy"]
REFIT = pd.Timestamp("2017-01-01")
JUMP_PENALTY = 100.0
REGIME_COLORS = {0: "#accce1", 1: "#efb3b0"}
RETURN_COLOR = "#127b8d"


def draw_panel(ax, asset, labels, excess, start, end):
    returns = excess.loc[labels.index]
    if labels.empty or returns.isna().any():
        raise ValueError(f"Incomplete labels or excess returns for {asset}")

    periods = (labels != labels.shift()).fillna(True).cumsum()
    edges = list(labels.index) + [end + pd.Timedelta(days=1)]
    for _, run in labels.groupby(periods):
        stop = edges[labels.index.get_loc(run.index[-1]) + 1]
        ax.axvspan(run.index[0], stop, color=REGIME_COLORS[run.iloc[0]], lw=0)

    wealth = (1 + returns).cumprod()
    ax.plot(wealth.index, wealth / wealth.iloc[0], color=RETURN_COLOR, lw=0.9)
    ax.axhline(1, color="grey", lw=0.8, ls="--")
    ax.set_xlim(start, end + pd.Timedelta(days=1))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylabel("Cum. excess return")
    ax.set_title(config.ABBREVIATIONS[asset], pad=17)
    ax.text(0, 1.02, f"{start:%b %Y}–{end:%b %Y}", transform=ax.transAxes,
            fontsize=9, va="bottom")
    ax.legend(handles=[
        Line2D([], [], color=RETURN_COLOR, label="Cumulative excess return"),
        Patch(facecolor=REGIME_COLORS[0], label="Bull regime"),
        Patch(facecolor=REGIME_COLORS[1], label="Bear regime"),
    ], loc="upper left", fontsize=7, frameon=True)


def main():
    _, excess, _, _ = load_processed()
    saved_labels, _ = load_labels(ASSETS)
    start, end = training_window(REFIT)
    single_panels = config.PROJECT_DIR / "1_Identification" / "plots" / "jm_labels"
    single_panels.mkdir(parents=True, exist_ok=True)

    with plt.rc_context({"font.family": "serif"}):
        combined, axes = plt.subplots(len(ASSETS), 1, figsize=(11, 8.25), layout="constrained")
        combined.get_layout_engine().set(hspace=0.12)
        for ax, asset in zip(axes, ASSETS):
            labels = saved_labels[asset][(REFIT, JUMP_PENALTY)].loc[start:end].dropna()
            draw_panel(ax, asset, labels, excess[asset], start, end)

            single, panel = plt.subplots(figsize=(11, 2.5), layout="constrained")
            draw_panel(panel, asset, labels, excess[asset], start, end)
            single.savefig(single_panels / f"jm_{config.ABBREVIATIONS[asset]}.pdf", bbox_inches="tight")
            plt.close(single)

        combined.savefig(OUTPUT / "jm_labels.pdf", bbox_inches="tight")
        plt.close(combined)

    # All assets in two figures, in the look of the other thesis figures.
    _, _, _, category = load_processed()
    sectors = [a for a in config.ABBREVIATIONS if category.get(a) == "Sector"]
    others = [config.BENCHMARK] + [a for a in config.ABBREVIATIONS
                                   if a not in sectors and a != config.BENCHMARK]
    all_labels, _ = load_labels(sectors + others)
    labels_grid(sectors, all_labels, excess, start, end, "jm_labels_sectors.pdf", 8.6)
    labels_grid(others, all_labels, excess, start, end, "jm_labels_other.pdf", 9.8)


GRID_STYLE = {"font.family": "serif", "font.size": 8, "axes.edgecolor": "#c5cdd1",
              "xtick.color": "#4f5f68", "ytick.color": "#4f5f68"}


def labels_grid(assets, all_labels, excess, start, end, filename, height):
    """One panel per asset, two columns: the in-sample JM labels (refit REFIT, penalty
    JUMP_PENALTY) as bands behind the cumulative excess return (log scale)."""
    nrows = -(-len(assets) // 2)
    with plt.rc_context(GRID_STYLE):
        fig, axes = plt.subplots(nrows, 2, figsize=(7.2, height), sharex=True)
        for ax, asset in zip(axes.flat, assets):
            labels = all_labels[asset][(REFIT, JUMP_PENALTY)].loc[start:end].dropna()
            returns = excess[asset].loc[labels.index]
            if labels.empty or returns.isna().any():
                raise ValueError(f"Incomplete labels or excess returns for {asset}")
            periods = (labels != labels.shift()).fillna(True).cumsum()
            edges = list(labels.index) + [end + pd.Timedelta(days=1)]
            for _, run in labels.groupby(periods):
                stop = edges[labels.index.get_loc(run.index[-1]) + 1]
                ax.axvspan(run.index[0], stop, color=REGIME_COLORS[run.iloc[0]], lw=0)
            wealth = (1 + returns).cumprod()
            wealth = wealth / wealth.iloc[0]
            ax.plot(wealth.index, wealth, color=RETURN_COLOR, lw=0.7)
            ax.axhline(1, color="grey", lw=0.6, ls="--")
            ax.set_yscale("log")
            # Ticks at 1, 2, 5, ...; finer when the series moves within a narrow range.
            narrow = wealth.max() / wealth.min() < 4
            subs = (1, 1.2, 1.5, 2, 3, 5, 7) if narrow else (1, 2, 5)
            ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=subs))
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
            ax.yaxis.set_minor_locator(mticker.NullLocator())
            ax.set_xlim(start, end + pd.Timedelta(days=1))
            ax.xaxis.set_major_locator(mdates.YearLocator(2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            ax.tick_params(axis="x", labelbottom=True)
            ax.tick_params(which="both", length=2, labelsize=7.5)
            ax.set_title(config.ABBREVIATIONS[asset], loc="left", fontsize=8.5)
        for ax in axes.flat[len(assets):]:
            ax.set_visible(False)
        fig.supylabel("Cumulative excess return (log scale)", fontsize=8)
        fig.legend(handles=[Line2D([], [], color=RETURN_COLOR, lw=1, label="Cumulative excess return"),
                            Patch(facecolor=REGIME_COLORS[0], label="Bull regime"),
                            Patch(facecolor=REGIME_COLORS[1], label="Bear regime")],
                   loc="lower center", ncol=3, frameon=False, prop={"family": "serif", "size": 8},
                   bbox_to_anchor=(0.5, 0.0), handlelength=1.4, columnspacing=1.4)
        fig.subplots_adjust(left=0.09, right=0.98, top=0.97, bottom=0.6 / height,
                            hspace=0.45, wspace=0.18)
        fig.savefig(OUTPUT / filename, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
