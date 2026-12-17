"""
single_asset_performance.py
===========================
Single-asset performance of the regime forecasts: the 0/1 strategy against buy-and-hold
(B&H) for all 22 return series, main specification JM-XGB, 2007-01-03 to 2026-09-30.
design_choices.md, Section 12.24. Nothing is re-estimated.

Both strategies are run through the portfolio backtest (src/portfolios.py, backtest) with
one risky asset, so returns, costs, turnover and wealth are defined exactly as in the
portfolio evaluation:
    0/1  weight 1 on days forecast bull, 0 (risk-free) on days forecast bear; the forecast
         dated d (information up to the close of d-1) sets the weight of day d;
    B&H  weight 1 on every day.
Both start from 100 % in the risk-free asset, so the first day pays the cost of buying in
(5 bp one-way, config.COST), as every portfolio does. Measures: src/portfolios.py, performance
(excess return x 252, volatility x sqrt(252), Sharpe, maximum drawdown of the total-return
wealth curve, one-way turnover per year, average exposure); annual transaction costs
= cost x mean(||w - w_pre||_1) x 252 = 2 x turnover x 5 bp.

Sharpe ratio test: src/evaluation.py, sharpe_difference_test (Ledoit & Wolf 2008, studentized
circular block bootstrap, block length by Algorithm 3.1, 10,000 samples), as the main
portfolio comparisons (4_Evaluation/ledoit_wolf_tests.py). Holm over the 22 tests. The
previous method (stationary bootstrap) is reported next to it for comparison.

Run from the project folder:
    python 4_Evaluation/single_asset_performance.py            # performance, tables, figures
    python 4_Evaluation/single_asset_performance.py --tests    # LW tests (slow; resumable,
                                                               # one file per asset)
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import sys
import time
from multiprocessing import Pool
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pandas as pd

from src import config
from src.data import load_processed
from src.evaluation import sharpe_difference_test, sharpe_difference_test_stationary
from src.portfolios import backtest, performance
from src.prediction import strategy_01

TABLE_DIR = PROJECT_DIR / "4_Evaluation" / "tables"
PLOT_DIR = PROJECT_DIR / "4_Evaluation" / "plots"
TEST_DIR = config.RESULTS_DIR / "sharpe_tests" / "single_asset"
OUT_FILE = config.RESULTS_DIR / "single_asset_performance.pkl"
D = config.TRADING_DAYS
EXAMPLES = [config.BENCHMARK, "Financials", "Energy"]


def name(a):
    return "LargeCap" if a == config.BENCHMARK else config.ABBREVIATIONS[a]


def num(x, d=1):
    return f"{x:.{d}f}".replace("-", "$-$")


def pval(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def holm(p):
    p = pd.Series(p, dtype=float)
    order = p.sort_values().index
    adj = (p[order] * np.arange(len(p), 0, -1)).cummax().clip(upper=1.0)
    return adj.reindex(p.index)


# =============================================================================
# Data and backtests
# =============================================================================
def load():
    returns, excess, rf, category = load_processed()
    fc = pd.read_pickle(config.REGIME_FORECASTS_FILE)
    days = excess.loc[config.TEST_START:config.TEST_END].index
    sectors = [a for a in excess.columns if category.get(a) == "Sector" and a not in config.EXCLUDE_ASSETS]
    others = [a for a in excess.columns
              if a not in sectors and a != config.BENCHMARK and a not in config.EXCLUDE_ASSETS]
    assets = sectors + [config.BENCHMARK] + others
    bear = fc["bear"].loc[days, assets].astype(bool)
    assert bear.index.equals(days) and len(days) == 4967
    return returns, excess, rf, bear, assets, sectors, days


def run_backtests(returns, excess, rf, bear, assets, days):
    out = {}
    for a in assets:
        R, E = returns[[a]], excess[[a]]
        weight = (~bear[a]).astype(float)
        s01 = backtest(lambda day, t, w_pre: np.array([weight[day]]), R, E, rf, days)
        bh = backtest(lambda day, t, w_pre: np.array([1.0]), R, E, rf, days)
        # Check: identical to the 0/1 strategy used to choose h and lambda (src/prediction.py).
        assert np.allclose(s01["excess"], strategy_01(excess[a], bear[a]).loc[days], atol=1e-15)
        out[a] = {"0/1": s01, "B&H": bh}
    return out


def perf(bt):
    p = performance(bt)
    p["Cost"] = config.COST * bt["turnover"].mean() * D
    return p


def performance_table(bts):
    rows = {}
    for a, d in bts.items():
        for s in ("B&H", "0/1"):
            for k, v in perf(d[s]).items():
                rows.setdefault(a, {})[(k, s)] = v
    t = pd.DataFrame(rows).T
    t.columns = pd.MultiIndex.from_tuples(t.columns)
    return t


# =============================================================================
# Sharpe ratio tests (slow; one file per asset)
# =============================================================================
def test_file(a):
    return TEST_DIR / f"{a.replace('&', '_').replace(' ', '_')}.pkl"


def run_test(a):
    if test_file(a).exists():
        return a, "cached"
    returns, excess, rf, bear, assets, sectors, days = load()
    d = run_backtests(returns, excess, rf, bear, [a], days)[a]
    s01, bh = d["0/1"]["excess"], d["B&H"]["excess"]
    t0 = time.time()
    new = sharpe_difference_test(s01, bh)
    old = sharpe_difference_test_stationary(s01, bh)
    pd.to_pickle({"new": new, "old": old, "seconds": time.time() - t0}, test_file(a))
    print(f"{a}: b = {new['Block length']}, diff = {new['Difference']:.3f}, p = {new['p-value']:.3f} "
          f"(old {old['p-value']:.3f}), {time.time() - t0:.0f}s", flush=True)
    return a, "done"


def load_tests(assets):
    rows, coverage = {}, {}
    for a in assets:
        r = pd.read_pickle(test_file(a))
        new, old = r["new"], r["old"]
        rows[a] = {"Sharpe 0/1": new["Sharpe"], "Sharpe B&H": new["Sharpe (baseline)"],
                   "Diff": new["Difference"], "SE": new["SE"], "CI low": new["CI low"],
                   "CI high": new["CI high"], "p": new["p-value"], "Block": new["Block length"],
                   "Old p": old["p-value"], "Old CI low": old["CI low"], "Old CI high": old["CI high"],
                   "Seconds": r["seconds"]}
        coverage[a] = new["Coverage"]
    t = pd.DataFrame(rows).T
    t["p Holm"] = holm(t["p"])
    t["Old p Holm"] = holm(t["Old p"])
    return t, pd.DataFrame(coverage).T


# =============================================================================
# Tables
# =============================================================================
def main_latex(perf_t, tests):
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Single-asset performance: 0/1 strategy versus buy-and-hold, 2007--2026}",
        r"\label{tab:single_asset_main}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Excess return (\%)} & \multicolumn{2}{c}{Volatility (\%)}"
        r" & \multicolumn{2}{c}{Sharpe ratio} & & \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"Asset & B\&H & 0/1 & B\&H & 0/1 & B\&H & 0/1 & $\Delta$SR & $p$ \\",
        r"\midrule",
    ]
    for i, a in enumerate(perf_t.index):
        if i in (10, 11):
            lines.append(r"\midrule")
        r, t = perf_t.loc[a], tests.loc[a]
        star = r"$^{\dagger}$" if t["p Holm"] < 0.05 else ""
        lines.append(
            f"{name(a)} & {num(100 * r[('Return', 'B&H')])} & {num(100 * r[('Return', '0/1')])} & "
            f"{num(100 * r[('Volatility', 'B&H')])} & {num(100 * r[('Volatility', '0/1')])} & "
            f"{num(r[('Sharpe', 'B&H')], 2)} & {num(r[('Sharpe', '0/1')], 2)} & "
            f"{num(t['Diff'], 2)}{star} & {pval(t['p'])} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize",
        r"Main specification, 4{,}967 trading days from 3 January 2007 to 30 September 2026."
        r" 0/1: in the asset on days forecast bullish, in the risk-free asset on days forecast"
        r" bearish; B\&H: in the asset on every day. Annualised excess return ($\times 252$),"
        r" volatility ($\times\sqrt{252}$) and Sharpe ratio after transaction costs of 5 bp"
        r" one-way, including the initial purchase. $\Delta$SR: Sharpe ratio of 0/1 minus B\&H;"
        r" $p$: two-sided, studentized circular block bootstrap of Ledoit and Wolf (2008), block"
        r" length by their Algorithm 3.1, 10{,}000 samples. $^{\dagger}$: significant at 5\% after"
        r" Holm adjustment over the 22 tests.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def full_perf_latex(perf_t):
    cols = [("Return", 100, 1, "Excess return (\\%)"), ("Volatility", 100, 1, "Volatility (\\%)"),
            ("Sharpe", 1, 2, "Sharpe ratio"), ("MDD", 100, 1, "Max. drawdown (\\%)"),
            ("Turnover", 1, 2, "Turnover (per year)"), ("Cost", 100, 2, "Costs (\\% per year)"),
            ("Leverage", 100, 0, "Exposure (\\%)")]
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{{c[3]}}}" for c in cols)
    rule = "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(cols)))
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Single-asset performance: all measures, 2007--2026}",
        r"\label{tab:single_asset_full}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{l" + "rr" * len(cols) + "}",
        r"\toprule",
        " & " + head + r" \\",
        rule,
        "Asset" + " & B\\&H & 0/1" * len(cols) + r" \\",
        r"\midrule",
    ]
    for i, a in enumerate(perf_t.index):
        if i in (10, 11):
            lines.append(r"\midrule")
        r = perf_t.loc[a]
        cells = [num(m * r[(k, s)], d) for k, m, d, _ in cols for s in ("B&H", "0/1")]
        lines.append(f"{name(a)} & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize",
        r"As Table~\ref{tab:single_asset_main}. Maximum drawdown of the total-return wealth curve."
        r" Turnover: one-way, $\frac12\|w_t - w_{t^-}\|_1$ averaged and $\times 252$. Costs: 5 bp"
        r" times the two-way turnover per year, i.e.\ turnover $\times$ 0.10\%. B\&H pays only the"
        r" initial purchase. Exposure: average weight of the risky asset.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def tests_latex(tests):
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Sharpe ratio tests: 0/1 strategy minus buy-and-hold, 2007--2026}",
        r"\label{tab:single_asset_tests}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrcrrrr}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Ledoit--Wolf (2008)} & & \\",
        r"\cmidrule(lr){2-5}",
        r"Asset & $\Delta$SR & 95\% CI & $p$ & Holm $p$ & Block & Previous $p$ \\",
        r"\midrule",
    ]
    for i, (a, t) in enumerate(tests.iterrows()):
        if i in (10, 11):
            lines.append(r"\midrule")
        lines.append(f"{name(a)} & {num(t['Diff'], 3)} & [{num(t['CI low'], 3)}, {num(t['CI high'], 3)}] & "
                     f"{pval(t['p'])} & {pval(t['p Holm'])} & {int(t['Block'])} & {pval(t['Old p'])} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize",
        r"$\Delta$SR: annualised Sharpe ratio of the 0/1 strategy minus buy-and-hold (excess returns"
        r" after costs). Studentized circular block bootstrap of the paired daily excess returns"
        r" (Ledoit and Wolf, 2008), HAC standard error with the prewhitened quadratic spectral kernel,"
        r" block length chosen from \{1, 2, 5, 10, 21, 42, 63\} by their Algorithm 3.1 (1{,}000"
        r" pseudo series, 499 samples each), 10{,}000 samples; symmetric 95\% interval and two-sided"
        r" $p$. Holm: adjusted over the 22 tests. Previous $p$: stationary bootstrap, mean block 21,"
        r" not studentized (Section 10.2), for comparison.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


# =============================================================================
# Summary
# =============================================================================
def summary_counts(perf_t, tests, sectors):
    def c(idx):
        p, t = perf_t.loc[idx], tests.loc[idx]
        hi_sr = p[("Sharpe", "0/1")] > p[("Sharpe", "B&H")]
        return pd.Series({
            "Series": len(idx),
            "Higher Sharpe": int(hi_sr.sum()),
            "Significantly higher Sharpe (5%)": int(((t["Diff"] > 0) & (t["p"] < 0.05)).sum()),
            "Significantly higher Sharpe (Holm)": int(((t["Diff"] > 0) & (t["p Holm"] < 0.05)).sum()),
            "Significantly lower Sharpe (5%)": int(((t["Diff"] < 0) & (t["p"] < 0.05)).sum()),
            "Significantly lower Sharpe (Holm)": int(((t["Diff"] < 0) & (t["p Holm"] < 0.05)).sum()),
            "Lower volatility": int((p[("Volatility", "0/1")] < p[("Volatility", "B&H")]).sum()),
            "Smaller max. drawdown": int((p[("MDD", "0/1")] > p[("MDD", "B&H")]).sum()),
            "Higher excess return": int((p[("Return", "0/1")] > p[("Return", "B&H")]).sum()),
            "Higher Sharpe with higher return": int((hi_sr & (p[("Return", "0/1")] > p[("Return", "B&H")])).sum()),
            "Higher Sharpe with lower return": int((hi_sr & (p[("Return", "0/1")] <= p[("Return", "B&H")])).sum()),
        })
    return pd.DataFrame({"All 22": c(perf_t.index), "10 sectors": c(sectors)}).T


# =============================================================================
# Figures
# =============================================================================
COL_BH, COL_01 = "#6b6b6b", "#2370cd"


def wealth_panel(ax, d, title):
    import matplotlib.ticker as mticker
    for s, col, lw in (("B&H", COL_BH, 0.9), ("0/1", COL_01, 1.1)):
        w = (1 + d[s]["total"]).cumprod()
        ax.plot(w.index, w, color=col, lw=lw, label=s)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:g}"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_title(title, fontsize=9)
    ax.grid(axis="y", color="#e0e0e0", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=7, length=0)


def figures(bts, assets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    PLOT_DIR.mkdir(exist_ok=True)
    sup = "Wealth of 1 USD invested on 3 January 2007: cumulative total return after costs (log scale)"

    fig, axes = plt.subplots(6, 4, figsize=(11, 14), sharex=True)
    for ax, a in zip(axes.flat, assets):
        wealth_panel(ax, bts[a], name(a))
    for ax in list(axes.flat)[len(assets):]:
        ax.set_visible(False)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.98, 0.995))
    fig.suptitle(sup, fontsize=10, x=0.02, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(PLOT_DIR / "single_asset_wealth_all.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, a in zip(axes, EXAMPLES):
        wealth_panel(ax, bts[a], name(a))
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(sup, fontsize=9, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "single_asset_wealth_examples.pdf", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
if __name__ == "__main__":
    returns, excess, rf, bear, assets, sectors, days = load()

    if "--tests" in sys.argv:
        TEST_DIR.mkdir(parents=True, exist_ok=True)
        todo = [a for a in assets if not test_file(a).exists()]
        print(f"{len(todo)} tests to run", flush=True)
        with Pool(int(os.environ.get("N_WORKERS", 4))) as pool:
            pool.map(run_test, todo, chunksize=1)
        sys.exit(0)

    bts = run_backtests(returns, excess, rf, bear, assets, days)
    perf_t = performance_table(bts)
    figures(bts, assets)
    TABLE_DIR.mkdir(exist_ok=True)
    (TABLE_DIR / "single_asset_full.tex").write_text(full_perf_latex(perf_t))
    out = {"performance": perf_t}

    pd.set_option("display.width", 250)
    print(perf_t.round(3).to_string())

    if all(test_file(a).exists() for a in assets):
        tests, coverage = load_tests(assets)
        counts = summary_counts(perf_t, tests, sectors)
        (TABLE_DIR / "single_asset_main.tex").write_text(main_latex(perf_t, tests))
        (TABLE_DIR / "single_asset_tests.tex").write_text(tests_latex(tests))
        out.update({"tests": tests, "coverage": coverage, "counts": counts})
        print(tests.astype(float).round(3).to_string())
        print(counts.T.to_string())
        # Sharpe from the test (population moments) vs performance (ddof = 1): only rounding.
        print("max |Sharpe test - performance|:",
              float(np.abs(tests["Sharpe 0/1"].astype(float) - perf_t[("Sharpe", "0/1")]).max()))
    else:
        print("Tests missing; run with --tests first.")
    pd.to_pickle(out, OUT_FILE)
