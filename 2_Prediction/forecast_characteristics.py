"""
forecast_characteristics.py
===========================
Properties of the final out-of-sample regime forecasts of the main specification
(JM-XGB; no HMM, no sector-specific features). Descriptive only. design_choices.md,
Section 12.22.

Input (only read, nothing is re-estimated):
    results/forecasts/regime_forecasts.pkl  (written by 2_Prediction/02_xgboost.ipynb,
    src/prediction.py: select_halflife, select_jump_penalty, final_forecasts)
        bear          daily 0/1 forecast (smoothed bear probability > 0.5), 2007-01-03..2026-09-30
        jump_penalty  the penalty chosen at each of the 40 refit dates (Algorithm 2)
        halflife      the smoothing half-life chosen once per asset (2002-2006)

Definitions, as in the identification statistics (1_Identification/regime_characteristics.py,
Section 12.21), applied to the single forecast series of the test period:
    switch      a day whose forecast differs from the previous trading day's
    per year    switches / (number of test days / 252)
    duration    average length (trading days) of the runs of consecutive days with the same
                forecast; the first and last run are cut by the ends of the period and are
                counted as they are (as the spells cut by the training window there).

Outputs:
    2_Prediction/tables/forecast_characteristics.tex
    2_Prediction/tables/forecast_regime_table.tex      (the combined evaluation table)
    2_Prediction/tables/forecast_conditional_returns.tex
    2_Prediction/tables/forecast_sector_agreement.tex
    2_Prediction/tables/forecast_bear_sector_distribution.tex
    2_Prediction/plots/chosen_jump_penalty_heatmap.pdf
    2_Prediction/plots/bear_sector_count.pdf
    results/forecast_characteristics.pkl

Run from the project folder:  python 2_Prediction/forecast_characteristics.py
"""

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap

from src import config
from src.data import load_processed

TABLE_DIR = PROJECT_DIR / "2_Prediction" / "tables"
PLOT_DIR = PROJECT_DIR / "2_Prediction" / "plots"
OUT_FILE = config.RESULTS_DIR / "forecast_characteristics.pkl"
D = config.TRADING_DAYS
LAMBDAS = list(config.JUMP_PENALTIES)

# One-hue sequential ramp, light -> dark, one step per candidate penalty (ordered categories).
BLUES = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#6aabf1", "#519ced",
         "#338ced", "#2370cd", "#1b64be", "#0f4a96", "#0e3d7e"]
INK, MUTED = "#1f1f1f", "#6b6b6b"


def name(a):
    return "LargeCap" if a == config.BENCHMARK else config.ABBREVIATIONS[a]


def fmt_lam(x):
    return f"{x:.3g}"


# =============================================================================
# Data
# =============================================================================
def load():
    _, excess, _, category = load_processed()
    fc = pd.read_pickle(config.REGIME_FORECASTS_FILE)
    days = excess.loc[config.TEST_START:config.TEST_END].index
    sectors = [a for a in excess.columns if category.get(a) == "Sector" and a not in config.EXCLUDE_ASSETS]
    others = [a for a in excess.columns
              if a not in sectors and a != config.BENCHMARK and a not in config.EXCLUDE_ASSETS]
    assets = sectors + [config.BENCHMARK] + others                 # 10 sectors, LargeCap, 11 others
    bear = fc["bear"].loc[days, assets].astype(bool)
    assert bear.index.equals(days) and not bear.isna().any().any()
    lam = fc["jump_penalty"].loc[config.TEST_START:config.TEST_END, assets]
    assert lam.isin(LAMBDAS).all().all(), "a chosen penalty is not on the grid"
    exret = excess.loc[days, assets]
    assert not exret.isna().any().any()
    return bear, lam, fc["halflife"][assets], sectors, exret


# =============================================================================
# 1. Characteristics per asset
# =============================================================================
def runs(b):
    """Lengths and states of the runs of consecutive days with the same forecast."""
    x = b.to_numpy()
    new = np.r_[True, x[1:] != x[:-1]]
    return np.bincount(np.cumsum(new) - 1), x[new]


def asset_table(bear, lam, halflife, exret):
    """
    One row per asset. The forecast on day d (bear[d]) is made from the features of day d-1
    and is paired with the realised excess return of day d (close d-1 to close d), as in
    the 0/1 strategy (src/prediction.py, strategy_01). Mean x 252 and std (ddof=1) x sqrt(252).
    """
    years = len(bear) / D
    rows = {}
    for a in bear.columns:
        b = bear[a]
        length, state = runs(b)
        switches = len(length) - 1
        rows[a] = {
            "Half-life": halflife[a],
            "Median penalty": lam[a].median(),
            "Min penalty": lam[a].min(),
            "Max penalty": lam[a].max(),
            "Bear share (%)": 100 * b.mean(),
            "Switches": switches,
            "Switches per year": switches / years,
            "Bull duration": length[~state].mean(),
            "Bear duration": length[state].mean(),
            "N bull": int((~b).sum()),
            "N bear": int(b.sum()),
            "Bull mean (%)": 100 * exret[a][~b].mean() * D,
            "Bear mean (%)": 100 * exret[a][b].mean() * D,
            "Bull vol (%)": 100 * exret[a][~b].std() * np.sqrt(D),
            "Bear vol (%)": 100 * exret[a][b].std() * np.sqrt(D),
        }
    out = pd.DataFrame(rows).T
    out["Mean diff (bull - bear)"] = out["Bull mean (%)"] - out["Bear mean (%)"]
    out["Vol diff (bear - bull)"] = out["Bear vol (%)"] - out["Bull vol (%)"]
    return out


def pattern_counts(t, sectors):
    """Number of series with a higher mean after bullish and a higher vol after bearish forecasts."""
    def count(x):
        hi_mean = x["Mean diff (bull - bear)"] > 0
        hi_vol = x["Vol diff (bear - bull)"] > 0
        return pd.Series({"Series": len(x), "Higher mean after bullish": int(hi_mean.sum()),
                          "Higher vol after bearish": int(hi_vol.sum()),
                          "Both": int((hi_mean & hi_vol).sum())})
    return pd.DataFrame({"All 22": count(t), "10 sectors": count(t.loc[sectors])}).T


def conditional_latex(t, counts):
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Excess returns and volatility conditional on the out-of-sample regime forecasts, 2007--2026}",
        r"\label{tab:forecast_conditional_returns}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Days} & \multicolumn{3}{c}{Excess return (\% ann.)}"
        r" & \multicolumn{3}{c}{Volatility (\% ann.)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
        r"Asset & Bullish & Bearish & Bullish & Bearish & Bull $-$ bear & Bullish & Bearish & Bear $-$ bull \\",
        r"\midrule",
    ]
    f = lambda x: f"{x:.1f}".replace("-", "$-$")
    for i, (a, r) in enumerate(t.iterrows()):
        if i in (10, 11):
            lines.append(r"\midrule")
        lines.append(f"{name(a)} & {int(r['N bull'])} & {int(r['N bear'])} & {f(r['Bull mean (%)'])} & "
                     f"{f(r['Bear mean (%)'])} & {f(r['Mean diff (bull - bear)'])} & {f(r['Bull vol (%)'])} & "
                     f"{f(r['Bear vol (%)'])} & {f(r['Vol diff (bear - bull)'])} \\\\")
    c = counts
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize",
        r"Main specification, 4{,}967 trading days from 3 January 2007 to 30 September 2026. The"
        r" forecast for day $t$ is formed from information up to the close of day $t-1$ and is"
        r" compared with the realised excess return of day $t$ (total return minus the daily"
        r" risk-free rate, the previous day's 3-month T-bill yield / 252). Mean $\times 252$,"
        r" standard deviation $\times\sqrt{252}$; arithmetic, no transaction costs."
        f" Higher excess return after bullish forecasts: {c.loc['All 22', 'Higher mean after bullish']}"
        f" of 22 series ({c.loc['10 sectors', 'Higher mean after bullish']} of 10 sectors);"
        f" higher volatility after bearish forecasts: {c.loc['All 22', 'Higher vol after bearish']}"
        f" of 22 ({c.loc['10 sectors', 'Higher vol after bearish']} of 10 sectors).",
        r"\end{minipage}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


SUMMARY_COLS = ["Bear share (%)", "Switches per year", "Bull duration", "Bear duration"]


def asset_latex(t):
    summary = t[SUMMARY_COLS].agg(["median", "min", "max"])
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Characteristics of the out-of-sample regime forecasts, 2007--2026}",
        r"\label{tab:forecast_characteristics}",
        r"\small",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Jump penalty $\lambda^*$} & Bearish & \multicolumn{2}{c}{Switches}"
        r" & \multicolumn{2}{c}{Avg. duration (days)} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"Asset & $h^*$ & Median & [Min, max] & days (\%) & Total & Per year & Bullish & Bearish \\",
        r"\midrule",
    ]
    for i, (a, r) in enumerate(t.iterrows()):
        if i in (10, 11):
            lines.append(r"\midrule")
        lines.append(
            f"{name(a).replace('&', r'\&')} & {int(r['Half-life'])} & {fmt_lam(r['Median penalty'])} & "
            f"[{fmt_lam(r['Min penalty'])}, {fmt_lam(r['Max penalty'])}] & {r['Bear share (%)']:.1f} & "
            f"{int(r['Switches'])} & {r['Switches per year']:.1f} & "
            f"{r['Bull duration']:.0f} & {r['Bear duration']:.0f} \\\\")
    lines.append(r"\midrule")
    for stat in ["median", "min", "max"]:
        s = summary.loc[stat]
        lines.append(f"{stat.capitalize()} (22 series) & & & & {s['Bear share (%)']:.1f} & & "
                     f"{s['Switches per year']:.1f} & {s['Bull duration']:.0f} & {s['Bear duration']:.0f} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize",
        r"Forecasts of the main specification, 4{,}967 trading days from 3 January 2007 to"
        r" 30 September 2026. $h^*$: smoothing half-life chosen once per asset on 2002--2006."
        r" $\lambda^*$: jump penalty chosen at each of the 40 semiannual refit dates; with an even"
        r" number of refits the median is the mean of the two middle values and may lie between"
        r" two grid values. Bearish:"
        r" smoothed bear probability above 0.5. A switch is a day whose forecast differs from the"
        r" previous day's; per year = switches divided by the number of days / 252. Duration:"
        r" average length of the runs of consecutive days with the same forecast, the first and"
        r" last run cut by the ends of the period.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def combined_latex(t):
    """The single evaluation table: selection, persistence and conditional excess returns."""
    cols = ["Bear share (%)", "Switches per year", "Bull duration", "Bear duration",
            "Bull mean (%)", "Bear mean (%)", "Bull vol (%)", "Bear vol (%)"]
    summary = t[cols].agg(["median", "min", "max"])
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Out-of-sample regime forecasts of JM-XGB, 2007--2026}",
        r"\label{tab:forecast_regime_table}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r" & & & Bearish & Switches & \multicolumn{2}{c}{Avg. duration (days)}"
        r" & \multicolumn{2}{c}{Excess return (\% ann.)} & \multicolumn{2}{c}{Volatility (\% ann.)} \\",
        r"\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
        r"Asset & $h^*$ & $\tilde\lambda^*$ & days (\%) & per year & Bullish & Bearish"
        r" & Bullish & Bearish & Bullish & Bearish \\",
        r"\midrule",
    ]
    for i, (a, r) in enumerate(t.iterrows()):
        if i in (10, 11):
            lines.append(r"\midrule")
        lines.append(
            f"{name(a)} & {int(r['Half-life'])} & {fmt_lam(r['Median penalty'])} & "
            f"{r['Bear share (%)']:.1f} & {r['Switches per year']:.1f} & "
            f"{r['Bull duration']:.0f} & {r['Bear duration']:.0f} & "
            f"{r['Bull mean (%)']:.1f} & {r['Bear mean (%)']:.1f} & "
            f"{r['Bull vol (%)']:.1f} & {r['Bear vol (%)']:.1f} \\\\")
    lines.append(r"\midrule")
    for stat in ["median", "min", "max"]:
        s = summary.loc[stat]
        lines.append(f"{stat.capitalize()} (22) & & & {s['Bear share (%)']:.1f} & {s['Switches per year']:.1f} & "
                     f"{s['Bull duration']:.0f} & {s['Bear duration']:.0f} & "
                     f"{s['Bull mean (%)']:.1f} & {s['Bear mean (%)']:.1f} & "
                     f"{s['Bull vol (%)']:.1f} & {s['Bear vol (%)']:.1f} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize",
        r"Main specification, 4{,}967 trading days from 3 January 2007 to 30 September 2026."
        r" $h^*$: smoothing half-life chosen on 2002--2006. $\tilde\lambda^*$: median of the jump"
        r" penalties chosen at the 40 refit dates (the mean of the two middle values when they"
        r" differ). Bearish: smoothed bear probability above 0.5. Switches per year: days on which"
        r" the forecast differs from the previous day's, divided by the number of days / 252."
        r" Duration: average length of the runs of consecutive days with the same forecast."
        r" Excess return and volatility: daily excess returns on the days forecast bullish or"
        r" bearish (the forecast for day $t$ uses information up to day $t-1$), mean $\times 252$"
        r" and standard deviation $\times\sqrt{252}$. Median, min and max are taken column by"
        r" column over the 22 series. No transaction costs.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


# =============================================================================
# 2. Heatmap of the chosen jump penalty
# =============================================================================
def heatmap(lam, path):
    codes = lam.T.apply(lambda col: col.map({l: i for i, l in enumerate(LAMBDAS)})).to_numpy(float)
    n_assets, n_refits = codes.shape
    cmap = ListedColormap(BLUES)
    norm = BoundaryNorm(np.arange(-0.5, len(LAMBDAS)), cmap.N)

    fig, ax = plt.subplots(figsize=(10, 6.2))
    im = ax.pcolormesh(codes, cmap=cmap, norm=norm, edgecolors="white", linewidth=1.0)
    ax.set_ylim(n_assets, 0)                                         # first asset at the top
    ax.set_yticks(np.arange(n_assets) + 0.5)
    ax.set_yticklabels([name(a) for a in lam.columns], fontsize=8, color=INK)
    years = lam.index.year
    ticks = [i for i, d in enumerate(lam.index) if d.month == 1 and years[i] % 2 == 1]
    ax.set_xticks(np.array(ticks) + 0.5)
    ax.set_xticklabels([str(years[i]) for i in ticks], fontsize=8, color=INK)
    ax.set_xlabel("Refit date (semiannual; labels at January refits)", fontsize=9, color=MUTED)
    for y in (10, 11):                                               # sectors | LargeCap | others
        ax.axhline(y, color=INK, lw=1.2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, ticks=range(len(LAMBDAS)), fraction=0.035, pad=0.02)
    cb.ax.set_yticklabels([fmt_lam(l) for l in LAMBDAS], fontsize=8)
    cb.set_label(r"Chosen jump penalty $\lambda$", fontsize=9, color=MUTED)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 3. Differences across the sectors
# =============================================================================
def sector_statistics(bear, sectors):
    bs = bear[sectors]
    n_bear = bs.sum(axis=1)
    k = len(sectors)
    differ = pd.Series({a: (bs[a] != bear[config.BENCHMARK]).mean() for a in sectors})
    summary = pd.Series({
        "All sectors bullish": (n_bear == 0).mean(),
        "All sectors bearish": (n_bear == k).mean(),
        "Both bullish and bearish sectors": ((n_bear > 0) & (n_bear < k)).mean(),
        "Mean number of bearish sectors": n_bear.mean(),
        "Median number of bearish sectors": n_bear.median(),
    })
    dist = n_bear.value_counts().reindex(range(k + 1), fill_value=0)
    dist = pd.DataFrame({"Days": dist, "Share (%)": 100 * dist / len(n_bear),
                         "Cumulative (%)": 100 * dist.cumsum() / len(n_bear)})
    return differ, summary, dist, n_bear


def sector_latex(differ, summary, bear):
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Agreement of the sector forecasts, 2007--2026}",
        r"\label{tab:forecast_sector_agreement}",
        r"\small",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Sector & Differs from LargeCap (\% of days) & Bearish (\% of days) \\",
        r"\midrule",
    ]
    for a in differ.sort_values().index:
        lines.append(f"{name(a)} & {100 * differ[a]:.1f} & {100 * bear[a].mean():.1f} \\\\")
    lines += [
        r"\midrule",
        f"Median (10 sectors) & {100 * differ.median():.1f} & {100 * bear[differ.index].mean().median():.1f} \\\\",
        r"\midrule",
        r"\multicolumn{3}{l}{\textit{Share of trading days (\%)}} \\",
        f"All 10 sectors bullish & \\multicolumn{{2}}{{c}}{{{100 * summary['All sectors bullish']:.1f}}} \\\\",
        f"All 10 sectors bearish & \\multicolumn{{2}}{{c}}{{{100 * summary['All sectors bearish']:.1f}}} \\\\",
        f"Both bullish and bearish sectors & \\multicolumn{{2}}{{c}}{{{100 * summary['Both bullish and bearish sectors']:.1f}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def distribution_latex(dist, summary):
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Number of sectors forecast as bearish per trading day, 2007--2026}",
        r"\label{tab:forecast_bear_sector_distribution}",
        r"\small",
        r"\begin{tabular}{l" + "c" * len(dist) + "}",
        r"\toprule",
        "Bearish sectors & " + " & ".join(str(i) for i in dist.index) + r" \\",
        r"\midrule",
        r"Days (\%) & " + " & ".join(f"{x:.1f}" for x in dist["Share (%)"]) + r" \\",
        r"Cumulative (\%) & " + " & ".join(f"{x:.1f}" for x in dist["Cumulative (%)"]) + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize",
        f"4{{,}}967 trading days. Mean number of bearish sectors "
        f"{summary['Mean number of bearish sectors']:.2f}, median "
        f"{summary['Median number of bearish sectors']:.0f}.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def count_figure(n_bear, sp_bear, path):
    from matplotlib.patches import Patch
    GREEN, RED = "#cde8d2", "#f5cccc"
    # Printed at about the text width (6.3 in), so fonts match the other figures.
    with plt.rc_context({"font.family": "serif", "font.size": 10}):
        fig, ax = plt.subplots(figsize=(7.2, 2.9))
        # Background: LargeCap (S&P 500) forecast, green when bullish and red when bearish.
        x = sp_bear.to_numpy()
        new = np.r_[True, x[1:] != x[:-1]]
        starts = np.flatnonzero(new)
        ends = np.r_[starts[1:], len(x)]
        idx = sp_bear.index
        for s, e in zip(starts, ends):
            ax.axvspan(idx[s], idx[min(e, len(x) - 1)], color=RED if x[s] else GREEN, lw=0, zorder=0)
        ax.fill_between(n_bear.index, n_bear.to_numpy(), step="post", color=BLUES[5], alpha=0.35, lw=0, zorder=1)
        ax.step(n_bear.index, n_bear.to_numpy(), where="post", color=BLUES[7], lw=0.6, zorder=2)
        ax.set_ylim(0, 10.3)
        ax.set_yticks(range(0, 11, 2))
        ax.set_xlim(n_bear.index[0], n_bear.index[-1])
        ax.set_ylabel("Bearish sectors (of 10)", fontsize=11, color="black")
        ax.grid(axis="y", color="#bdbdbd", lw=0.6)
        ax.set_axisbelow(False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("black")
        ax.tick_params(labelsize=10, colors="black", length=3)
        ax.legend(handles=[Patch(color=BLUES[5], alpha=0.5, label="Number of bearish sector forecasts"),
                           Patch(color=GREEN, label="LargeCap forecast bullish"),
                           Patch(color=RED, label="LargeCap forecast bearish")],
                  loc="lower center", fontsize=9.5, frameon=False, ncol=3, bbox_to_anchor=(0.5, 1.0),
                  handlelength=1.4, columnspacing=1.2)
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)


# =============================================================================
if __name__ == "__main__":
    bear, lam, halflife, sectors, exret = load()
    t = asset_table(bear, lam, halflife, exret)
    differ, summary, dist, n_bear = sector_statistics(bear, sectors)

    TABLE_DIR.mkdir(exist_ok=True)
    PLOT_DIR.mkdir(exist_ok=True)
    (TABLE_DIR / "forecast_characteristics.tex").write_text(asset_latex(t))
    (TABLE_DIR / "forecast_regime_table.tex").write_text(combined_latex(t))
    counts = pattern_counts(t, sectors)
    (TABLE_DIR / "forecast_conditional_returns.tex").write_text(conditional_latex(t, counts))
    h_dist = halflife.value_counts().reindex(config.SMOOTHING_HALFLIVES, fill_value=0)
    (TABLE_DIR / "forecast_sector_agreement.tex").write_text(sector_latex(differ, summary, bear))
    (TABLE_DIR / "forecast_bear_sector_distribution.tex").write_text(distribution_latex(dist, summary))
    heatmap(lam, PLOT_DIR / "chosen_jump_penalty_heatmap.pdf")
    count_figure(n_bear, bear[config.BENCHMARK], PLOT_DIR / "bear_sector_count.pdf")
    pd.to_pickle({"per_asset": t, "summary_across_assets": t[SUMMARY_COLS].agg(["median", "min", "max"]),
                  "differs_from_sp500": differ, "sector_summary": summary, "bear_sector_distribution": dist,
                  "n_bear_sectors": n_bear, "pattern_counts": counts, "halflife_distribution": h_dist},
                 OUT_FILE)

    pd.set_option("display.width", 220)
    print(len(bear), "days,", bear.index[0].date(), "to", bear.index[-1].date(), "|", len(lam), "refits")
    print(t.round(2).to_string())
    print(t[SUMMARY_COLS].agg(["median", "min", "max"]).round(2).to_string())
    print((100 * differ).round(1).sort_values().to_string())
    print(summary.round(4).to_string())
    print(dist.round(1).T.to_string())
    print("Half-life distribution:", h_dist.to_dict())
    print(counts.to_string())
    print(t[["N bull", "N bear", "Bull mean (%)", "Bear mean (%)", "Mean diff (bull - bear)",
             "Bull vol (%)", "Bear vol (%)", "Vol diff (bear - bull)"]].round(1).to_string())
    print("Off-grid medians:", [a for a in t.index if t.loc[a, "Median penalty"] not in LAMBDAS])
    by_year = n_bear.groupby(n_bear.index.year).mean()
    print("Mean bearish sectors by year:"); print(by_year.round(1).to_string())
