"""
forecast_inference.py
=====================
Economic relevance of the final out-of-sample regime forecasts (main specification
JM-XGB): statistical inference for conditional returns, relative sector returns and
the cross-sectional bull-minus-bear spread. design_choices.md, Section 12.23.

Nothing is re-estimated. Inputs:
    results/forecasts/regime_forecasts.pkl  (bear: forecast FOR each date; the forecast of
                                             day d uses information up to the close of d-1)
    data/processed (src/data.py, load_processed): total and excess returns
    results/forecast_characteristics.pkl    (descriptive statistics, only read, for checks)

Pairing: the forecast dated d is paired with the return dated d (no further shift).

Methods
    1. Per series: OLS  exret_t = a + b * bull_t + e_t  (src/evaluation.py, regime_separation),
       Newey-West (Bartlett) standard errors, lag floor(4 (T/100)^(2/9)) = 9 for T = 4,967
       (rule fixed in Section 10 before the results were seen). Sensitivity: lags 21 and 63.
       Holm correction over the 22 series (two-sided p-values).
       Volatility difference (bear - bull): circular block bootstrap of the paired days
       (return, forecast), block length 21 trading days, 10,000 samples (sensitivity 63);
       95 % percentile interval and a two-sided p-value of the percentile test.
    2. Relative sector returns: sector total return minus S&P 500 total return (the
       risk-free rate cancels), same regression on the sector's own forecast.
    3. Cross-section: on days with at least one bull and one bear sector, the equal-weighted
       mean return of the bull sectors minus that of the bear sectors. Mean over those days
       with a Newey-West SE on the full trading calendar (src/evaluation.py, masked_mean_hac).

Outputs:
    4_Evaluation/tables/forecast_return_differences.tex
    4_Evaluation/tables/forecast_relative_sector_returns.tex
    4_Evaluation/tables/forecast_cross_section.tex
    results/forecast_inference.pkl

Run from the project folder:  python 4_Evaluation/forecast_inference.py
"""

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pandas as pd
from scipy import stats

from src import config
from src.data import load_processed
from src.evaluation import circular_block_indices, masked_mean_hac, regime_separation

TABLE_DIR = PROJECT_DIR / "4_Evaluation" / "tables"
OUT_FILE = config.RESULTS_DIR / "forecast_inference.pkl"
D = config.TRADING_DAYS
N_BOOT = config.BOOTSTRAP_SAMPLES          # 10,000
VOL_BLOCK = 21                            # trading days (sensitivity: 63)
SENSITIVITY_LAGS = (21, 63)


def name(a):
    return "LargeCap" if a == config.BENCHMARK else config.ABBREVIATIONS[a]


def num(x, d=1):
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$")


def pval(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def holm(p):
    """Holm (1979) step-down adjusted p-values."""
    p = pd.Series(p)
    order = p.sort_values().index
    m = len(p)
    adj = (p[order] * np.arange(m, 0, -1)).cummax().clip(upper=1.0)
    return adj.reindex(p.index)


# =============================================================================
# Data
# =============================================================================
def load():
    returns, excess, _, category = load_processed()
    fc = pd.read_pickle(config.REGIME_FORECASTS_FILE)
    days = excess.loc[config.TEST_START:config.TEST_END].index
    sectors = [a for a in excess.columns if category.get(a) == "Sector" and a not in config.EXCLUDE_ASSETS]
    others = [a for a in excess.columns
              if a not in sectors and a != config.BENCHMARK and a not in config.EXCLUDE_ASSETS]
    assets = sectors + [config.BENCHMARK] + others
    bear = fc["bear"].loc[days, assets].astype(bool)
    # Same dates, no gaps, no shift: forecast for day d next to the return of day d.
    assert bear.index.equals(days) and len(days) == 4967
    E = excess.loc[days, assets]
    R = returns.loc[days, assets]
    assert not E.isna().any().any() and not R.isna().any().any()
    return bear, E, R, sectors


# =============================================================================
# 1. Conditional excess returns and volatility
# =============================================================================
def vol_bootstrap(r, bear, block, n_boot, rng):
    """Circular block bootstrap of the paired days: vol(bear) - vol(bull), annualised."""
    r = r.to_numpy(float)
    b = bear.to_numpy(bool)
    T = len(r)
    est = (r[b].std(ddof=1) - r[~b].std(ddof=1)) * np.sqrt(D)
    idx = circular_block_indices(T, block, n_boot, rng)     # (n_boot, T)
    rr, bb = r[idx], b[idx]
    def vol(mask):
        n = mask.sum(axis=1)
        s1 = np.where(mask, rr, 0).sum(axis=1)
        s2 = np.where(mask, rr ** 2, 0).sum(axis=1)
        return np.sqrt((s2 - s1 ** 2 / n) / (n - 1)) * np.sqrt(D)
    diff = vol(bb) - vol(~bb)
    lo, hi = np.quantile(diff, [0.025, 0.975])
    p = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
    return est, lo, hi, p


def conditional_inference(bear, E, rng):
    rows = {}
    for a in bear.columns:
        s = regime_separation(E[a], bear[a])
        sens = {f"p (lag {L})": regime_separation(E[a], bear[a], lags=L)["p-value"] for L in SENSITIVITY_LAGS}
        v, vlo, vhi, vp = vol_bootstrap(E[a], bear[a], VOL_BLOCK, N_BOOT, rng)
        _, _, _, vp63 = vol_bootstrap(E[a], bear[a], 63, N_BOOT, rng)
        rows[a] = {"Bull days": s["Bull days"], "Bear days": s["Bear days"],
                   "Mean bull": 100 * s["Mean bull (ann.)"], "Mean bear": 100 * s["Mean bear (ann.)"],
                   "Diff": 100 * s["Difference (ann.)"], "CI low": 100 * s["CI low (ann.)"],
                   "CI high": 100 * s["CI high (ann.)"], "t": s["t-stat"], "p": s["p-value"],
                   "Lags": s["Lags"], **sens,
                   "Vol diff": 100 * v, "Vol CI low": 100 * vlo, "Vol CI high": 100 * vhi,
                   "Vol p": vp, "Vol p (block 63)": vp63}
    t = pd.DataFrame(rows).T
    t["p Holm"] = holm(t["p"].astype(float))
    t["Vol p Holm"] = holm(t["Vol p"].astype(float))
    return t


def counts_table(t, sectors):
    def c(x):
        d = x["Diff"].astype(float)
        return pd.Series({
            "Series": len(x),
            "Diff > 0": int((d > 0).sum()), "Diff < 0": int((d < 0).sum()),
            "Diff > 0, p < 0.05": int(((d > 0) & (x["p"] < 0.05)).sum()),
            "Diff < 0, p < 0.05": int(((d < 0) & (x["p"] < 0.05)).sum()),
            "Holm p < 0.05": int((x["p Holm"] < 0.05).sum()),
            "Vol diff > 0": int((x["Vol diff"] > 0).sum()),
            "Vol diff > 0, p < 0.05": int(((x["Vol diff"] > 0) & (x["Vol p"] < 0.05)).sum()),
            "Vol Holm p < 0.05": int((x["Vol p Holm"] < 0.05).sum()),
            "Sign test p (diff > 0)": stats.binomtest(int((d > 0).sum()), len(x), 0.5).pvalue,
            "Sign test p (vol diff > 0)": stats.binomtest(int((x["Vol diff"] > 0).sum()), len(x), 0.5).pvalue,
        })
    return pd.DataFrame({"All 22": c(t), "10 sectors": c(t.loc[sectors])}).T


def conditional_latex(t, counts):
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Excess returns after bullish and bearish forecasts: differences and inference, 2007--2026}",
        r"\label{tab:forecast_return_differences}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lrrrcrrrcr}",
        r"\toprule",
        r" & \multicolumn{5}{c}{Excess return, bull $-$ bear (pp ann.)}"
        r" & \multicolumn{4}{c}{Volatility, bear $-$ bull (pp ann.)} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-10}",
        r"Asset & Bull & Bear & Diff. & 95\% CI & $p$ (Holm) & Diff. & 95\% CI & & $p$ (Holm) \\",
        r"\midrule",
    ]
    for i, (a, r) in enumerate(t.iterrows()):
        if i in (10, 11):
            lines.append(r"\midrule")
        lines.append(
            f"{name(a)} & {num(r['Mean bull'])} & {num(r['Mean bear'])} & {num(r['Diff'])} & "
            f"[{num(r['CI low'])}, {num(r['CI high'])}] & {pval(r['p'])} ({pval(r['p Holm'])}) & "
            f"{num(r['Vol diff'])} & [{num(r['Vol CI low'])}, {num(r['Vol CI high'])}] & & "
            f"{pval(r['Vol p'])} ({pval(r['Vol p Holm'])}) \\\\")
    a, s = counts.loc["All 22"], counts.loc["10 sectors"]
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize",
        r"Main specification, 4{,}967 trading days, 3 January 2007 to 30 September 2026. The forecast"
        r" dated $t$ uses information up to the close of $t-1$ and is paired with the excess return"
        r" of day $t$. Bull, Bear: annualised mean daily excess return (\%, $\times 252$) on days"
        r" forecast bullish and bearish. Return difference: OLS of the daily excess return on a"
        r" constant and a bullish dummy, Newey--West standard errors with"
        r" $\lfloor 4(T/100)^{2/9}\rfloor = 9$ lags; 95\% CI = estimate $\pm 1.96$ SE; two-sided"
        r" $p$, Holm-adjusted over the 22 series in parentheses. Volatility difference: annualised"
        r" standard deviation on bearish minus bullish days; circular block bootstrap of the"
        r" paired days (return, forecast), block length 21 days, 10{,}000 samples; percentile"
        r" interval and two-sided percentile $p$-value."
        f" Return difference positive for {a['Diff > 0']} of 22 series ({s['Diff > 0']} of 10 sectors),"
        f" significant at 5\\% for {a['Diff > 0, p < 0.05']} positive and {a['Diff < 0, p < 0.05']}"
        f" negative differences, {a['Holm p < 0.05']} after Holm. Volatility higher after bearish"
        f" forecasts for {a['Vol diff > 0']} of 22 ({s['Vol diff > 0']} of 10 sectors),"
        f" {a['Vol Holm p < 0.05']} significant after Holm.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


# =============================================================================
# 2. Relative sector returns
# =============================================================================
def relative_inference(bear, R, sectors):
    rows = {}
    for a in sectors:
        rel = R[a] - R[config.BENCHMARK]
        s = regime_separation(rel, bear[a])
        rows[a] = {"Bull": 100 * s["Mean bull (ann.)"], "Bear": 100 * s["Mean bear (ann.)"],
                   "Diff": 100 * s["Difference (ann.)"], "CI low": 100 * s["CI low (ann.)"],
                   "CI high": 100 * s["CI high (ann.)"], "p": s["p-value"],
                   **{f"p (lag {L})": regime_separation(rel, bear[a], lags=L)["p-value"] for L in SENSITIVITY_LAGS}}
    t = pd.DataFrame(rows).T
    t["p Holm"] = holm(t["p"])
    return t


def relative_latex(t):
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Sector returns relative to the S\&P 500 after the sector's bullish and bearish forecasts, 2007--2026}",
        r"\label{tab:forecast_relative_sector_returns}",
        r"\small",
        r"\begin{tabular}{lrrrcc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Relative return (\% ann.)} & & & \\",
        r"\cmidrule(lr){2-3}",
        r"Sector & Bullish & Bearish & Bull $-$ bear (pp) & 95\% CI & $p$ (Holm) \\",
        r"\midrule",
    ]
    for a, r in t.iterrows():
        lines.append(f"{name(a)} & {num(r['Bull'])} & {num(r['Bear'])} & {num(r['Diff'])} & "
                     f"[{num(r['CI low'])}, {num(r['CI high'])}] & {pval(r['p'])} ({pval(r['p Holm'])}) \\\\")
    pos = int((t["Diff"] > 0).sum())
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize",
        r"Daily total return of the sector minus that of the S\&P 500 (the risk-free rate cancels),"
        r" on days on which the sector's own forecast is bullish or bearish; annualised mean"
        r" ($\times 252$). Bull $-$ bear: OLS on a bullish dummy, Newey--West standard errors with 9"
        r" lags, 95\% CI = estimate $\pm 1.96$ SE, two-sided $p$, Holm-adjusted over the 10 sectors in"
        f" parentheses. Bullish forecasts go with a higher relative return for {pos} of 10 sectors.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


# =============================================================================
# 3. Cross-section: bull sectors minus bear sectors on the same day
# =============================================================================
def cross_section(bear, R, sectors):
    bs = bear[sectors]
    n_bear = bs.sum(axis=1)
    mixed = (n_bear > 0) & (n_bear < len(sectors))
    bull_ret = R[sectors].where(~bs).mean(axis=1)
    bear_ret = R[sectors].where(bs).mean(axis=1)
    spread = (bull_ret - bear_ret).where(mixed, 0.0)            # full calendar; 0 off the mixed days
    out = {}
    for label, L in [("main", None)] + [(f"lag {L}", L) for L in SENSITIVITY_LAGS]:
        m, se, lag = masked_mean_hac(spread.to_numpy(), mixed.to_numpy(), lags=L)
        z = m / se
        out[label] = {"mean": m, "se": se, "lags": lag, "p": 2 * (1 - stats.norm.cdf(abs(z)))}
    m, se, lag, p = out["main"]["mean"], out["main"]["se"], out["main"]["lags"], out["main"]["p"]
    s = spread[mixed]
    res = pd.Series({
        "Trading days": len(bear), "Mixed days": int(mixed.sum()),
        "Mean bull sectors (bp/day)": 1e4 * bull_ret[mixed].mean(),
        "Mean bear sectors (bp/day)": 1e4 * bear_ret[mixed].mean(),
        "Spread (bp/day)": 1e4 * m,
        "CI low (bp/day)": 1e4 * (m - 1.959964 * se), "CI high (bp/day)": 1e4 * (m + 1.959964 * se),
        "Spread (% ann.)": 100 * m * D,
        "CI low (% ann.)": 100 * (m - 1.959964 * se) * D, "CI high (% ann.)": 100 * (m + 1.959964 * se) * D,
        "Share positive (%)": 100 * (s > 0).mean(),
        "t": m / se, "p": p, "Lags": lag,
        "p (lag 21)": out["lag 21"]["p"], "p (lag 63)": out["lag 63"]["p"],
    })
    # Naive check (compressed series, iid SE), for documentation only.
    res["p (iid, compressed)"] = 2 * (1 - stats.norm.cdf(abs(s.mean() / (s.std(ddof=1) / np.sqrt(len(s))))))
    return res


def cross_latex(c):
    rows = [
        ("Trading days in the test period", f"{int(c['Trading days']):,}".replace(",", "{,}")),
        ("Days with at least one bullish and one bearish sector", f"{int(c['Mixed days']):,}".replace(",", "{,}")),
        ("Mean return, bullish sectors (bp/day)", num(c["Mean bull sectors (bp/day)"], 2)),
        ("Mean return, bearish sectors (bp/day)", num(c["Mean bear sectors (bp/day)"], 2)),
        ("Spread, bullish $-$ bearish (bp/day)", num(c["Spread (bp/day)"], 2)),
        ("\\quad 95\\% CI (bp/day)", f"[{num(c['CI low (bp/day)'], 2)}, {num(c['CI high (bp/day)'], 2)}]"),
        ("Spread, annualised (\\%, $\\times 252$)", num(c["Spread (% ann.)"], 2)),
        ("\\quad 95\\% CI (\\%)", f"[{num(c['CI low (% ann.)'], 2)}, {num(c['CI high (% ann.)'], 2)}]"),
        ("Two-sided $p$-value", pval(c["p"])),
        ("Share of days with a positive spread (\\%)", num(c["Share positive (%)"], 1)),
    ]
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Bullish minus bearish sectors on the same day, 2007--2026}",
        r"\label{tab:forecast_cross_section}",
        r"\small",
        r"\begin{tabular}{lr}",
        r"\toprule",
    ] + [f"{k} & {v} \\\\" for k, v in rows] + [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize",
        r"On each day with at least one bullish and one bearish sector forecast: the equal-weighted"
        r" mean total return of the bullish sectors minus that of the bearish sectors. The mean is"
        r" taken over these days; its Newey--West standard error (9 lags) is computed on the full"
        r" trading calendar, with the other days contributing zero, so that the lags are measured"
        r" in trading days. The annualised spread is a conditional return difference"
        r" ($\times 252$), not the return of an implementable strategy: it ignores transaction"
        r" costs and is defined only on the days with mixed forecasts.",
        r"\end{minipage}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


# =============================================================================
if __name__ == "__main__":
    bear, E, R, sectors = load()
    rng = np.random.default_rng(config.RANDOM_STATE)

    cond = conditional_inference(bear, E, rng)
    counts = counts_table(cond, sectors)
    rel = relative_inference(bear, R, sectors)
    cross = cross_section(bear, R, sectors)

    # Check against the descriptive table (forecast_characteristics.py).
    desc = pd.read_pickle(config.RESULTS_DIR / "forecast_characteristics.pkl")["per_asset"]
    assert np.allclose(cond["Mean bull"].astype(float), desc.loc[cond.index, "Bull mean (%)"].astype(float))
    assert np.allclose(cond["Mean bear"].astype(float), desc.loc[cond.index, "Bear mean (%)"].astype(float))
    assert np.allclose(cond["Vol diff"].astype(float), desc.loc[cond.index, "Vol diff (bear - bull)"].astype(float))

    TABLE_DIR.mkdir(exist_ok=True)
    (TABLE_DIR / "forecast_return_differences.tex").write_text(conditional_latex(cond, counts))
    (TABLE_DIR / "forecast_relative_sector_returns.tex").write_text(relative_latex(rel))
    (TABLE_DIR / "forecast_cross_section.tex").write_text(cross_latex(cross))
    pd.to_pickle({"conditional": cond, "counts": counts, "relative": rel, "cross_section": cross,
                  "settings": {"lags": "floor(4 (T/100)^(2/9))", "sensitivity lags": SENSITIVITY_LAGS,
                               "vol block": VOL_BLOCK, "n_boot": N_BOOT, "seed": config.RANDOM_STATE}},
                 OUT_FILE)

    pd.set_option("display.width", 250)
    print(cond.drop(columns=["t"]).astype(float).round(3).to_string())
    print(counts.T.to_string())
    print(rel.astype(float).round(3).to_string())
    print(cross.round(4).to_string())
