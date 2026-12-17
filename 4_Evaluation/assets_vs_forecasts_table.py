"""
Table tab:assets_vs_forecasts: aggregate universe (A), sector universe with the
S&P 500 forecast for all ten sectors (B) and sector universe with own sector
forecasts (C), plus grouped EW (design_choices.md, Sections 12.15 and 12.27).

Reads the saved results only:
  results/common_sector_forecast.pkl   performance table of A, B, C
  results/grouped_ew.pkl                grouped EW backtest
  results/sharpe_tests/ledoit_wolf.pkl  Ledoit-Wolf tests (B - A, C - B, grouped - A)
and writes 4_Evaluation/tables/assets_vs_forecasts.tex.
"""
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import pandas as pd

from src import config
from src.portfolios import performance

OUT = PROJECT / "4_Evaluation" / "tables" / "assets_vs_forecasts.tex"
MODELS = ["EW", "MinVar", "MV"]
SPECS = ["A: aggregate", "B: common sector forecast", "C: own sector forecasts"]
LABELS = {"A: aggregate": "A: Aggregate",
          "B: common sector forecast": "B: Sectors, common forecast",
          "C: own sector forecasts": "C: Sectors, own forecasts"}


def num(x, d=2):
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$")


def main():
    common = pd.read_pickle(config.RESULTS_DIR / "common_sector_forecast.pkl")["table"]
    tests = pd.read_pickle(config.RESULTS_DIR / "sharpe_tests" / "ledoit_wolf.pkl")["tests"]

    grouped = pd.read_pickle(config.RESULTS_DIR / "grouped_ew.pkl")[("Grouped EW (JM-XGB)", False)]
    gw = grouped["weights"]
    sectors = [a for a in gw.columns if a in list(config.ABBREVIATIONS)[:10]]
    g = performance(grouped)
    g_cash = (gw.sum(axis=1) < 1e-9).mean()
    g_lc = gw[sectors].sum(axis=1).mean()

    def row(label, sharpe, mdd, cash, lc, diff=None, p=None):
        d = "" if diff is None else num(diff)
        pv = "" if p is None else f"{p:.3f}"
        return (f"{label} & {sharpe:.3f} & {num(100 * mdd, 1)} & {100 * cash:.1f} & "
                f"{100 * lc:.1f} & {d} & {pv} \\\\")

    body = []
    for i, m in enumerate(MODELS):
        if i:
            body.append(r"\midrule")
        body.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{m}}}}} \\")
        for s in SPECS:
            r = common.loc[(m, s)]
            diff = p = None
            if s.startswith("B"):
                t = tests.loc[("Common vs S&P 500", m)]
                diff, p = t["Difference"], t["LW p-value"]
            elif s.startswith("C"):
                t = tests.loc[("Sectors vs common", m)]
                diff, p = t["Difference"], t["LW p-value"]
            body.append(row(LABELS[s], r["Sharpe"], r["MDD"], r["Cash days"], r["Large-cap weight"], diff, p))
        if m == "EW":
            t = tests.loc[("Grouped sectors vs S&P 500", "EW")]
            body.append(row(r"Grouped EW$^{a}$", g["Sharpe"], g["MDD"], g_cash, g_lc,
                            t["Difference"], t["LW p-value"]))

    n_days = len(gw.loc[config.TEST_START:config.TEST_END])
    tex = "\n".join([
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Additional assets or sector forecasts: JM-XGB portfolios, 2007--2026}",
        r"\label{tab:assets_vs_forecasts}",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r" & Sharpe & MDD & Full-cash & Large-cap & $\Delta$SR & $p$ \\",
        r" & ratio & (\%) & days (\%) & weight (\%) & & \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize",
        rf"{n_days:,}".replace(",", "{,}") + r" trading days from 3 January 2007 to 30 September 2026. "
        r"A: aggregate universe (S\&P~500 and 11 other assets, own forecasts). "
        r"B: sector universe in which all ten sectors receive the S\&P~500 forecast. "
        r"C: sector universe with individual sector forecasts. "
        r"Net Sharpe ratio after transaction costs of 5 bp one-way. MDD: maximum drawdown. "
        r"Full-cash days: share of days on which the cash rule moves the portfolio fully into "
        r"the risk-free asset. Large-cap weight: average weight of the S\&P~500 (A) or the sum of "
        r"the ten sectors (B, C, grouped EW). "
        r"$\Delta$SR: Sharpe ratio of the row minus that of the row above within the same model "
        r"(B $-$ A and C $-$ B); $^{a}$grouped EW minus A. "
        r"$p$: two-sided, studentized circular block bootstrap of Ledoit and Wolf (2008), "
        r"block length by their Algorithm 3.1, 10{,}000 samples.",
        r"\end{minipage}",
        r"\end{table}",
        "",
    ])
    OUT.write_text(tex)
    print(tex)


if __name__ == "__main__":
    main()
