"""
Figures of the univariate HMM benchmark (design_choices.md, Section 12.10) for the
ten sectors: raw out-of-sample bear probabilities and the 0/1 strategy's Sharpe ratio.

Reads the results saved by 2_Prediction/02c_hmm.ipynb (results/hmm_univariate/), so
run that notebook first. Run from the project folder:
    .venv/bin/python thesis/figures/hmm_figures.py

Writes, next to this file:
    hmm_annualised_sharpe.pdf/.png    Sharpe ratio, HMM 0/1 and buy-and-hold
    hmm_bear_probability.pdf/.png     weekly averages of the daily bear probabilities
    hmm_sector_results.pdf/.png       the two figures above in one
    hmm_sectors/<sector>.pdf          bull/bear forecasts behind the total-return index
    hmm_sector_regimes.pdf            the ten sector figures, one per page
"""

import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().parent
PROJECT_DIR = OUT.parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src import config  # noqa: E402
from src.data import load_processed  # noqa: E402

# ----------------------------------------------------------------------------- style
INK, MUTED, GRID = "#1b2f3d", "#4f5f68", "#e3e6e8"
DOT, STEM = "#1b5868", "#9aabb1"
BULL, BEAR, MID = "#93c8a0", "#e5867e", "#fbf6ea"
CMAP = LinearSegmentedColormap.from_list("bear", [BULL, MID, BEAR])
TRADING_COST_BP = 5

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": False,
    "savefig.dpi": 200,
})

# ----------------------------------------------------------------------------- data
returns, excess, _, category = load_processed()
behaviour = pd.read_pickle(config.HMM_DIR / "behaviour.pkl")
forecasts = pd.read_pickle(config.HMM_DIR / "forecasts.pkl")
sectors = [a for a in behaviour.index if category[a] == "Sector"]
proba = forecasts["proba"][sectors]
bear = forecasts["bear"][sectors]
test_start, test_end = proba.index[0], proba.index[-1]
weekly = proba.resample("W").mean()


def save(fig, name, png=True):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    if png:
        fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- panels
def draw_sharpe(ax, ticks, labels=True):
    """Dumbbell: HMM 0/1 (filled) against buy-and-hold (open), one row per sector."""
    hmm = behaviour.loc[sectors, "Sharpe, HMM"].to_numpy()
    bh = behaviour.loc[sectors, "Sharpe, buy-and-hold"].to_numpy()
    y = np.arange(len(sectors))
    ax.hlines(y, np.minimum(hmm, bh), np.maximum(hmm, bh), color=STEM, lw=2, zorder=1)
    ax.scatter(hmm, y, s=60, color=DOT, zorder=3, label="HMM 0/1")
    ax.scatter(bh, y, s=80, facecolor="white", edgecolor=DOT, lw=2, zorder=3, label="Buy and hold")
    ax.set_yticks(y, sectors if labels else [])
    ax.set_ylim(len(sectors) - 0.5, -0.5)
    ax.set_xticks(ticks)
    ax.set_xlim(ticks[0], ticks[-1])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.2f}")
    ax.grid(axis="x", color=GRID)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def draw_heatmap(ax):
    """Weekly averages of the raw daily bear probabilities, one row per sector."""
    x0, x1 = mdates.date2num(test_start), mdates.date2num(test_end)
    for i, s in enumerate(sectors):
        ax.imshow(weekly[s].to_numpy()[None, :], cmap=CMAP, vmin=0, vmax=1, aspect="auto",
                  extent=(x0, x1, i + 0.47, i - 0.47), interpolation="nearest")
    ax.set_xlim(x0, x1)
    ax.set_ylim(len(sectors) - 0.5, -0.5)
    ax.set_yticks(range(len(sectors)), sectors)
    years = range(test_start.year, test_end.year + 1, 3)
    ax.set_xticks([mdates.date2num(pd.Timestamp(year=y, month=1, day=1)) for y in years],
                  [str(y) for y in years])
    ax.tick_params(length=0)


def draw_colorbar(cax):
    cax.imshow(np.linspace(0, 1, 256)[None, :], cmap=CMAP, aspect="auto", extent=(0, 1, 0, 1))
    cax.axvline(0.5, color="#8a7a6a", lw=1)
    cax.set_yticks([])
    cax.set_xticks([0, 0.5, 1], ["0%", "50% threshold", "100%"])
    cax.tick_params(length=0, labelsize=10)


# ----------------------------------------------------------------------------- 1. Sharpe
fig, ax = plt.subplots(figsize=(8.8, 4.3))
draw_sharpe(ax, np.arange(0, 0.91, 0.15))
ax.legend(loc="lower right", bbox_to_anchor=(1, 1.02), ncol=2, frameon=False)
fig.text(0.0, -0.04, f"HMM 0/1 includes one-way trading costs of {TRADING_COST_BP} basis points.",
         color=MUTED, fontsize=10)
save(fig, "hmm_annualised_sharpe")

# ----------------------------------------------------------------------------- 2. Heatmap
fig = plt.figure(figsize=(8.8, 4.5))
ax = fig.add_axes([0.25, 0.25, 0.73, 0.73])
cax = fig.add_axes([0.25, 0.10, 0.43, 0.035])
draw_heatmap(ax)
draw_colorbar(cax)
fig.text(0.0, -0.02, "Weekly averages of raw daily HMM forecasts.", color=MUTED, fontsize=10)
save(fig, "hmm_bear_probability")

# ----------------------------------------------------------------------------- 3. Combined
fig = plt.figure(figsize=(11, 5.2))
ax_h = fig.add_axes([0.19, 0.24, 0.56, 0.56])
ax_s = fig.add_axes([0.79, 0.24, 0.17, 0.56])
cax = fig.add_axes([0.19, 0.12, 0.31, 0.025])
draw_heatmap(ax_h)
draw_sharpe(ax_s, np.arange(0, 0.76, 0.25), labels=False)
draw_colorbar(cax)
ax_h.set_title("Bear forecast probability", loc="left", fontweight="bold", fontsize=13)
ax_s.set_title("Annualised Sharpe ratio", loc="left", fontweight="bold", fontsize=13)
ax_s.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.1), frameon=False, fontsize=10)
fig.text(0.03, 0.95, "Univariate HMM across sectors", fontsize=22, fontweight="bold")
fig.text(0.03, 0.89, "Out-of-sample forecasts and strategy performance  ·  "
         f"{test_start:%B %Y}–{test_end:%B %Y}", color=MUTED, fontsize=12)
fig.text(0.03, 0.02, "Weekly averages of raw daily forecasts. Trading signals use the daily "
         f"probability directly. HMM 0/1 includes {TRADING_COST_BP} bp one-way trading costs.",
         color=MUTED, fontsize=10)
save(fig, "hmm_sector_results")


# ----------------------------------------------------------------------------- 4. Per sector
def sector_figure(sector):
    """Bull and bear forecasts as bands behind the sector's total-return index, two panels."""
    split = pd.Timestamp(year=(test_start.year + test_end.year + 1) // 2, month=1, day=1)
    periods = [(test_start, split - pd.Timedelta(days=1)), (split, test_end)]
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 5.6), gridspec_kw={"hspace": 0.45})
    for ax, (p0, p1) in zip(axes, periods):
        b = bear[sector].loc[p0:p1]
        idx = (1 + returns[sector].loc[b.index]).cumprod()
        idx = idx / idx.iloc[0]
        run_id = (b != b.shift()).cumsum()
        edges = list(b.index) + [b.index[-1] + pd.Timedelta(days=1)]
        for _, run in b.groupby(run_id):
            right = edges[b.index.get_loc(run.index[-1]) + 1]
            ax.axvspan(run.index[0], right, color=BEAR if run.iloc[0] else BULL, lw=0)
        ax.plot(idx.index, idx, color=INK, lw=1.3)
        ax.axhline(1, color=MUTED, lw=0.8, ls="--")
        ax.grid(axis="y", color="white", lw=1)
        ax.set_xlim(b.index[0], b.index[-1])
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_color("#c5cdd1")
        last = "" if p1.month == 12 else f"{p1:%B} "
        ax.set_title(f"{p0:%Y}–{last}{p1:%Y}", loc="left", fontweight="bold", fontsize=12)
    fig.supylabel("Total-return index", color=MUTED, x=0.04)
    fig.text(0.1, 1.07, sector, fontsize=22, fontweight="bold")
    fig.text(0.1, 1.02, "Out-of-sample HMM forecasts without smoothing", color=MUTED, fontsize=12)
    axes[0].legend(handles=[Line2D([], [], color=INK, lw=2, label="Sector total-return index"),
                            Patch(facecolor=BULL, label="Bull forecast"),
                            Patch(facecolor=BEAR, label="Bear forecast")],
                   loc="lower right", bbox_to_anchor=(1, 1.08), ncol=3, frameon=False)
    fig.text(0.1, 0.0, "Index rebased to 1 in each panel. Red shading indicates a daily bear "
             "probability above 0.5.", color=MUTED, fontsize=10)
    return fig


(OUT / "hmm_sectors").mkdir(exist_ok=True)
with PdfPages(OUT / "hmm_sector_regimes.pdf") as pdf:
    for s in sectors:
        fig = sector_figure(s)
        name = s.lower().replace(" ", "_")
        fig.savefig(OUT / "hmm_sectors" / f"{name}.pdf", bbox_inches="tight")
        if s == "Information Technology":
            fig.savefig(OUT / "hmm_sectors" / f"{name}.png", bbox_inches="tight")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

print("Saved the HMM figures to", OUT)
