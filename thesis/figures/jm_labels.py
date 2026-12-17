"""Draw the thesis illustration of in-sample jump model labels.

Run from the project root with `python thesis/figures/jm_labels.py`.
Uses the saved fits from `1_Identification/01_regimes.ipynb`.
"""

import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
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


if __name__ == "__main__":
    main()
