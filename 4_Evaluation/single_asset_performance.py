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
portfolio comparisons (4_Evaluation/ledoit_wolf_tests.py). Holm over the 22 tests.

Run from the project folder:
    python 4_Evaluation/single_asset_performance.py            # performance, tables, figures
    python 4_Evaluation/single_asset_performance.py --tests    # LW tests (slow; resumable,
                                                               # one file per asset)
    python 4_Evaluation/single_asset_performance.py --tests-index
                       # LW tests of 0/1 own vs 0/1 index for the 10 sectors (Section 12.28)

Thesis tables: 5.5 (single_asset_sectors.tex with LargeCap, see below), E.3
(single_asset_sr_mdd.tex, single_asset_tests.tex), 5.6 (single_asset_own_vs_index.tex) and E.6
(single_asset_own_vs_index_tests.tex).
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
from src.evaluation import sharpe_difference_test
from src.portfolios import backtest, performance
from src.prediction import sharpe_ratio, strategy_01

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
    pd.to_pickle({"new": new, "seconds": time.time() - t0}, test_file(a))
    print(f"{a}: b = {new['Block length']}, diff = {new['Difference']:.3f}, p = {new['p-value']:.3f} "
          f"{time.time() - t0:.0f}s", flush=True)
    return a, "done"


INDEX_TEST_DIR = TEST_DIR.parent / "single_asset_own_vs_index"


def index_test_file(a):
    return INDEX_TEST_DIR / f"{a.replace('&', '_').replace(' ', '_')}.pkl"


def run_index_test(a):
    """LW test of 0/1 own minus 0/1 index (LargeCap forecast) for one sector (Section 12.28)."""
    if index_test_file(a).exists():
        return a, "cached"
    returns, excess, rf, bear, assets, sectors, days = load()
    weight = (~bear[config.BENCHMARK]).astype(float)
    R, E = returns[[a]], excess[[a]]
    own = backtest(lambda day, t, w_pre: np.array([float(not bear.at[day, a])]), R, E, rf, days)
    idx = backtest(lambda day, t, w_pre: np.array([weight[day]]), R, E, rf, days)
    t0 = time.time()
    res = sharpe_difference_test(own["excess"], idx["excess"])
    pd.to_pickle({"new": res, "seconds": time.time() - t0}, index_test_file(a))
    print(f"{a}: b = {res['Block length']}, diff = {res['Difference']:.3f}, p = {res['p-value']:.3f}, "
          f"{time.time() - t0:.0f}s", flush=True)
    return a, "done"


def load_index_tests(sectors):
    rows = {}
    for a in sectors:
        r = pd.read_pickle(index_test_file(a))["new"]
        rows[a] = {"Diff": r["Difference"], "CI low": r["CI low"], "CI high": r["CI high"],
                   "p": r["p-value"], "Block": r["Block length"]}
    t = pd.DataFrame(rows).T
    t["p Holm"] = holm(t["p"])
    return t


def index_tests_latex(t):
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Sharpe ratio tests: 0/1 strategy on the sector's own forecast minus on the"
        r" LargeCap forecast, 2007--2026}",
        r"\label{tab:single_asset_own_vs_index_tests}",
        r"\small",
        r"\begin{tabular}{lrcrrr}",
        r"\toprule",
        r"Sector & $\Delta$SR & 95\% CI & $p$ & Holm $p$ & Block \\",
        r"\midrule",
    ]
    for a, r in t.iterrows():
        lines.append(f"{name(a)} & {num(r['Diff'], 3)} & [{num(r['CI low'], 3)}, {num(r['CI high'], 3)}] & "
                     f"{pval(r['p'])} & {pval(r['p Holm'])} & {int(r['Block'])} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize",
        r"$\Delta$SR: annualised Sharpe ratio of the 0/1 strategy on the sector's own JM-XGB forecast"
        r" minus the 0/1 strategy on the LargeCap (S\&P 500) forecast, excess returns after 5 bp"
        r" costs (Table~\ref{tab:single_asset_own_vs_index}). Studentized circular block bootstrap of"
        r" the paired daily excess returns (Ledoit and Wolf, 2008), block length by their"
        r" Algorithm 3.1, 10{,}000 samples; symmetric 95\% interval and two-sided $p$. Holm: adjusted"
        r" over the 10 sectors.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def load_tests(assets):
    rows, coverage = {}, {}
    for a in assets:
        r = pd.read_pickle(test_file(a))
        new = r["new"]
        rows[a] = {"Sharpe 0/1": new["Sharpe"], "Sharpe B&H": new["Sharpe (baseline)"],
                   "Diff": new["Difference"], "SE": new["SE"], "CI low": new["CI low"],
                   "CI high": new["CI high"], "p": new["p-value"], "Block": new["Block length"],
                   "Seconds": r["seconds"]}
        coverage[a] = new["Coverage"]
    t = pd.DataFrame(rows).T
    t["p Holm"] = holm(t["p"])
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
        r"\begin{tabular}{lrcrrr}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Ledoit--Wolf (2008)} & \\",
        r"\cmidrule(lr){2-5}",
        r"Asset & $\Delta$SR & 95\% CI & $p$ & Holm $p$ & Block \\",
        r"\midrule",
    ]
    for i, (a, t) in enumerate(tests.iterrows()):
        if i in (10, 11):
            lines.append(r"\midrule")
        lines.append(f"{name(a)} & {num(t['Diff'], 3)} & [{num(t['CI low'], 3)}, {num(t['CI high'], 3)}] & "
                     f"{pval(t['p'])} & {pval(t['p Holm'])} & {int(t['Block'])} \\\\")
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
        r" $p$. Holm: adjusted over the 22 tests.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def write_sr_mdd(perf_t, tests, assets, sectors):
    """single_asset_sectors.tex (10 sectors) and single_asset_sr_mdd.tex (all 22 series)."""
    others = [a for a in assets if a not in sectors and a != config.BENCHMARK]
    (TABLE_DIR / "single_asset_sectors.tex").write_text(sr_mdd_latex(
        perf_t, tests, [sectors],
        "Sharpe ratio and maximum drawdown of the sectors: 0/1 strategy versus buy-and-hold, 2007--2026",
        "tab:single_asset_sectors", "Sector"))
    (TABLE_DIR / "single_asset_sr_mdd.tex").write_text(sr_mdd_latex(
        perf_t, tests, [sectors, [config.BENCHMARK], others],
        "Sharpe ratio and maximum drawdown: 0/1 strategy versus buy-and-hold, all 22 series, 2007--2026",
        "tab:single_asset_sr_mdd", "Asset"))


def sr_mdd_latex(perf_t, tests, groups, caption, label, first_col):
    """
    Sharpe ratio and maximum drawdown, 0/1 versus B&H, for the assets in `groups` (a list of
    lists of assets, separated by a rule). Median and counts over all of them.
    """
    assets = [a for g in groups for a in g]
    n = len(assets)
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\small",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Sharpe ratio} & \multicolumn{3}{c}{Max. drawdown (\%)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        rf"{first_col} & B\&H & 0/1 & $\Delta$SR & B\&H & 0/1 & $\Delta$MDD \\",
        r"\midrule",
    ]
    for i, a in enumerate(assets):
        if i and any(a == g[0] for g in groups):
            lines.append(r"\midrule")
        r, t = perf_t.loc[a], tests.loc[a]
        mdd_bh, mdd_01 = 100 * r[("MDD", "B&H")], 100 * r[("MDD", "0/1")]
        lines.append(
            f"{name(a)} & {num(r[('Sharpe', 'B&H')], 2)} & {num(r[('Sharpe', '0/1')], 2)} & "
            f"{num(t['Diff'], 2)} & {num(mdd_bh)} & {num(mdd_01)} & "
            f"{num(mdd_01 - mdd_bh)} \\\\")
    r, t = perf_t.loc[assets], tests.loc[assets]
    n_holm = int((t["p Holm"].astype(float) < 0.05).sum())
    holm_text = ("none is" if n_holm == 0 else f"{n_holm} are") + " significant after Holm adjustment"
    med_bh, med_01 = 100 * r[("MDD", "B&H")].median(), 100 * r[("MDD", "0/1")].median()
    n_sr = int((r[("Sharpe", "0/1")] > r[("Sharpe", "B&H")]).sum())
    n_mdd = int((r[("MDD", "0/1")] > r[("MDD", "B&H")]).sum())
    lines += [
        r"\midrule",
        f"Median & {num(r[('Sharpe', 'B&H')].median(), 2)} & {num(r[('Sharpe', '0/1')].median(), 2)} & "
        f"{num(t['Diff'].astype(float).median(), 2)} & {num(med_bh)} & {num(med_01)} & "
        f"{num((100 * (r[('MDD', '0/1')] - r[('MDD', 'B&H')])).median())} \\\\",
        f"0/1 better (of {n}) & & & {n_sr} & & & {n_mdd} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize",
        r"Main specification, 4{,}967 trading days from 3 January 2007 to 30 September 2026."
        r" 0/1: in the asset on days forecast bullish by its own JM-XGB forecast, in the"
        r" risk-free asset on days forecast bearish; B\&H: in the asset on every day. Annualised"
        r" Sharpe ratio of excess returns after transaction costs of 5 bp one-way. $\Delta$SR: 0/1"
        r" minus B\&H, tested with the studentized circular block bootstrap of Ledoit and Wolf"
        f" (2008); {holm_text} over the 22 tests (Table~\\ref{{tab:single_asset_tests}})."
        r" Max.\ drawdown: largest fall of the total-return wealth curve after costs from a"
        r" previous peak. $\Delta$MDD: 0/1 minus B\&H in percentage points; positive = smaller"
        f" drawdown for 0/1. Median: column by column over the {n} series.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def index_signal_table(returns, excess, rf, bear, sectors, days, bts):
    """
    Third strategy for the sectors: 0/1 on the LargeCap (S&P 500) forecast. In the sector on
    days the LargeCap forecast is bullish, in the risk-free asset otherwise; same backtest,
    timing and 5 bp costs as the 0/1 strategy on the sector's own forecast. Answers whether
    the sector's own signal is more useful for trading the sector than the index signal.
    """
    weight = (~bear[config.BENCHMARK]).astype(float)
    rows = {}
    for a in sectors:
        idx = backtest(lambda day, t, w_pre: np.array([weight[day]]), returns[[a]], excess[[a]], rf, days)
        r = {}
        for s, bt in (("B&H", bts[a]["B&H"]), ("0/1 index", idx), ("0/1 own", bts[a]["0/1"])):
            pf = perf(bt)
            r[("Sharpe", s)], r[("MDD", s)] = pf["Sharpe"], pf["MDD"]
        r[("Differs", "")] = (bear[a] != bear[config.BENCHMARK]).mean()
        # Cost check: Sharpe ratios before costs (same strategies, cost 0).
        e, own, mkt = excess[a].loc[days], bear[a], bear[config.BENCHMARK]
        r[("Sharpe gross", "0/1 own")] = sharpe_ratio(strategy_01(e, own, 0.0))
        r[("Sharpe gross", "0/1 index")] = sharpe_ratio(strategy_01(e, mkt, 0.0))
        r[("Switches per year", "0/1 own")] = (own != own.shift()).iloc[1:].sum() / (len(days) / D)
        r[("Switches per year", "0/1 index")] = (mkt != mkt.shift()).iloc[1:].sum() / (len(days) / D)
        # Disagreement days: the sector's mean excess return (% ann.) where only one signal is in.
        out_own, out_idx = own & ~mkt, ~own & mkt
        r[("Disagree", "Days own out, index in")] = int(out_own.sum())
        r[("Disagree", "Return own out, index in")] = 100 * D * e[out_own].mean()
        r[("Disagree", "Days own in, index out")] = int(out_idx.sum())
        r[("Disagree", "Return own in, index out")] = 100 * D * e[out_idx].mean()
        rows[a] = r
    t = pd.DataFrame(rows).T
    t.columns = pd.MultiIndex.from_tuples(t.columns)
    return t


def own_vs_index_latex(t):
    """
    0/1 on the sector's own forecast versus 0/1 on the LargeCap forecast, in the layout of the
    thesis's sector table: Sharpe ratio and maximum drawdown, difference own minus index.
    Bold: own Sharpe ratio above the index Sharpe ratio (as 0/1 above B&H in that table).
    """
    def num(x, d=1):
        v = f"{x:.{d}f}"
        return (v.lstrip("-") if float(v) == 0 else v).replace("-", "$-$")

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Performance metrics: 0/1 strategy on the sector's own forecast versus on the"
        r" LargeCap forecast (2007--2026)}",
        r"\label{tab:single_asset_own_vs_index}",
        r"\small",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Sharpe ratio} & \multicolumn{3}{c}{Max. drawdown (\%)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Sector & 0/1 index & 0/1 own & $\Delta$SR & 0/1 index & 0/1 own & $\Delta$MDD \\",
        r"\midrule",
    ]
    sr, mdd = t["Sharpe"], t["MDD"]
    for a in t.index:
        own = num(sr.loc[a, "0/1 own"], 2)
        if sr.loc[a, "0/1 own"] > sr.loc[a, "0/1 index"]:
            own = rf"\textbf{{{own}}}"
        lines.append(
            f"{name(a)} & {num(sr.loc[a, '0/1 index'], 2)} & {own} & "
            f"{num(sr.loc[a, '0/1 own'] - sr.loc[a, '0/1 index'], 2)} & "
            f"{num(100 * mdd.loc[a, '0/1 index'])} & {num(100 * mdd.loc[a, '0/1 own'])} & "
            f"{num(100 * (mdd.loc[a, '0/1 own'] - mdd.loc[a, '0/1 index']))} \\\\")
    lines += [
        r"\midrule",
        f"Median & {num(sr['0/1 index'].median(), 2)} & {num(sr['0/1 own'].median(), 2)} & "
        f"{num((sr['0/1 own'] - sr['0/1 index']).median(), 2)} & "
        f"{num(100 * mdd['0/1 index'].median())} & {num(100 * mdd['0/1 own'].median())} & "
        f"{num(100 * (mdd['0/1 own'] - mdd['0/1 index']).median())} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        "",
        r"\begin{minipage}{0.75\linewidth}\footnotesize",
        r"\textit{Notes:} Main specification, 4{,}967 trading days. Both strategies hold the sector"
        r" or the risk-free asset. 0/1 own: in the sector on days forecast bullish by its own"
        r" JM-XGB forecast; 0/1 index: in the sector on days the LargeCap (S\&P 500) forecast is"
        r" bullish; in the risk-free asset otherwise. Annualised Sharpe ratio of excess returns"
        r" after transaction costs of 5 bp one-way. Max.\ drawdown: largest fall of the"
        r" total-return wealth curve after costs from a previous peak. $\Delta$SR, $\Delta$MDD:"
        r" own minus index; positive = higher Sharpe ratio or smaller drawdown with the sector's"
        r" own forecast. Bold: own Sharpe ratio above the index Sharpe ratio. Median: column by"
        r" column over the 10 sectors.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def index_signal_latex(t):
    def num(x, d=1):                       # as the module's num, but no "-0.00"
        v = f"{x:.{d}f}"
        return (v.lstrip("-") if float(v) == 0 else v).replace("-", "$-$")

    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Trading the sectors on their own forecast or on the LargeCap forecast:"
        r" Sharpe ratio and maximum drawdown, 2007--2026}",
        r"\label{tab:single_asset_sectors_index}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Sharpe ratio} & \multicolumn{4}{c}{Max. drawdown (\%)} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"Sector & B\&H & 0/1 index & 0/1 own & Own $-$ index & B\&H & 0/1 index & 0/1 own"
        r" & Own $-$ index \\",
        r"\midrule",
    ]
    def row(label, sr, mdd):
        return (f"{label} & {num(sr['B&H'], 2)} & {num(sr['0/1 index'], 2)} & {num(sr['0/1 own'], 2)} & "
                f"{num(sr['0/1 own'] - sr['0/1 index'], 2)} & {num(100 * mdd['B&H'])} & "
                f"{num(100 * mdd['0/1 index'])} & {num(100 * mdd['0/1 own'])} & "
                f"{num(100 * (mdd['0/1 own'] - mdd['0/1 index']))} \\\\")
    for a in t.index:
        lines.append(row(name(a), t.loc[a, "Sharpe"], t.loc[a, "MDD"]))
    sr, mdd = t["Sharpe"], t["MDD"]
    n_sr = int((sr["0/1 own"] > sr["0/1 index"]).sum())
    n_mdd = int((mdd["0/1 own"] > mdd["0/1 index"]).sum())
    med = lambda x: x.median()
    lines += [
        r"\midrule",
        f"Median & {num(med(sr['B&H']), 2)} & {num(med(sr['0/1 index']), 2)} & {num(med(sr['0/1 own']), 2)} & "
        f"{num(med(sr['0/1 own'] - sr['0/1 index']), 2)} & {num(100 * med(mdd['B&H']))} & "
        f"{num(100 * med(mdd['0/1 index']))} & {num(100 * med(mdd['0/1 own']))} & "
        f"{num(100 * med(mdd['0/1 own'] - mdd['0/1 index']))} \\\\",
        f"Own better (of {len(t)}) & & & & {n_sr} & & & & {n_mdd} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize",
        r"Main specification, 4{,}967 trading days from 3 January 2007 to 30 September 2026."
        r" All three strategies hold the sector or the risk-free asset. B\&H: in the sector on"
        r" every day. 0/1 index: in the sector on days the LargeCap (S\&P 500) forecast is"
        r" bullish. 0/1 own: in the sector on days the sector's own JM-XGB forecast is bullish."
        r" The forecast dated $t$ uses information up to the close of $t-1$. Annualised Sharpe"
        r" ratio of excess returns and maximum drawdown of the total-return wealth curve, both"
        r" after transaction costs of 5 bp one-way. Own $-$ index: positive = the sector's own"
        r" forecast gives the higher Sharpe ratio or the smaller drawdown. The two signals differ"
        f" on {100 * t[('Differs', '')].min():.0f}--{100 * t[('Differs', '')].max():.0f}\\% of the"
        r" days (Table~\ref{tab:forecast_sector_agreement}).",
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

    if "--tests-index" in sys.argv:
        INDEX_TEST_DIR.mkdir(parents=True, exist_ok=True)
        todo = [a for a in sectors if not index_test_file(a).exists()]
        print(f"{len(todo)} tests to run", flush=True)
        with Pool(int(os.environ.get("N_WORKERS", 4))) as pool:
            pool.map(run_index_test, todo, chunksize=1)
        sys.exit(0)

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
    idx_t = index_signal_table(returns, excess, rf, bear, sectors, days, bts)
    (TABLE_DIR / "single_asset_sectors_index.tex").write_text(index_signal_latex(idx_t))
    (TABLE_DIR / "single_asset_own_vs_index.tex").write_text(own_vs_index_latex(idx_t))
    if all(index_test_file(a).exists() for a in sectors):
        idx_tests = load_index_tests(sectors)
        (TABLE_DIR / "single_asset_own_vs_index_tests.tex").write_text(index_tests_latex(idx_tests))
        print(idx_tests.astype(float).round(3).to_string())
    print(idx_t.round(3).to_string())
    out = {"performance": perf_t, "sectors_index_signal": idx_t}

    pd.set_option("display.width", 250)
    print(perf_t.round(3).to_string())

    if all(test_file(a).exists() for a in assets):
        tests, coverage = load_tests(assets)
        counts = summary_counts(perf_t, tests, sectors)
        (TABLE_DIR / "single_asset_main.tex").write_text(main_latex(perf_t, tests))
        (TABLE_DIR / "single_asset_tests.tex").write_text(tests_latex(tests))
        write_sr_mdd(perf_t, tests, assets, sectors)
        out.update({"tests": tests, "coverage": coverage, "counts": counts})
        print(tests.astype(float).round(3).to_string())
        print(counts.T.to_string())
        # Sharpe from the test (population moments) vs performance (ddof = 1): only rounding.
        print("max |Sharpe test - performance|:",
              float(np.abs(tests["Sharpe 0/1"].astype(float) - perf_t[("Sharpe", "0/1")]).max()))
    else:
        print("Tests missing; run with --tests first.")
    pd.to_pickle(out, OUT_FILE)
