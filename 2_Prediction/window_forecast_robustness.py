"""
Training- and validation-window robustness of the regime forecasts (Stage 1), design_choices.md,
Section 11. The windows were fixed in advance; evaluating them on the forecast level (the
measures of "Evaluating the regime forecasts") was decided on 2026-12-10, after the portfolio
results of 11/3 were known. 5/5 is not in Section 11 and is reported as an extra.

Specifications (training/validation years):
    11/5  main specification (results/xgb_proba), h on 2002-2006, lambda on the preceding 5 years
    11/3  the same probabilities, h on 2004-2006, lambda on the preceding 3 years
    8/5   results/robustness_8_5/xgb_proba (run_window_forecasts.py), otherwise as 11/5
    5/5   results/robustness_5_5/xgb_proba, otherwise as 11/5 (not decided in advance)

For each: the forecast characteristics (2_Prediction/forecast_characteristics.py), sector
agreement, conditional return and volatility tests with Holm (4_Evaluation/forecast_inference.py),
relative sector returns and the cross-sectional spread, and the Sharpe ratio of the 0/1
strategy vs buy-and-hold (no Ledoit-Wolf test here; it is slow and run only for the main
specification).

Outputs: results/window_forecast_robustness.pkl,
         2_Prediction/tables/window_forecast_robustness.tex

Run from the project folder:  python 2_Prediction/window_forecast_robustness.py [11/5 11/3 8/5 5/5]
"""
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
for p in [PROJECT, PROJECT / "2_Prediction", PROJECT / "4_Evaluation"]:
    sys.path.insert(0, str(p))

import numpy as np
import pandas as pd

from src import config
from src.prediction import (load_forecasts, select_halflife, select_jump_penalty,
                            final_forecasts, strategy_01, sharpe_ratio)
import forecast_characteristics as fchar
import forecast_inference as finf

OUT_FILE = config.RESULTS_DIR / "window_forecast_robustness.pkl"
TABLE_FILE = PROJECT / "2_Prediction" / "tables" / "window_forecast_robustness.tex"

SPECS = {
    "11/5": dict(proba_dir=config.XGB_PROBA_DIR, h_start=config.FIRST_FORECAST, val_years=5),
    "11/3": dict(proba_dir=config.XGB_PROBA_DIR, h_start="2004-01-01", val_years=3),
    "8/5": dict(proba_dir=config.RESULTS_DIR / "robustness_8_5" / "xgb_proba",
                h_start=config.FIRST_FORECAST, val_years=5),
    "5/5": dict(proba_dir=config.RESULTS_DIR / "robustness_5_5" / "xgb_proba",
                h_start=config.FIRST_FORECAST, val_years=5),
}


def build_forecasts(assets, excess, proba_dir, h_start, val_years):
    proba = load_forecasts(assets, proba_dir)
    missing = [a for a in assets if a not in proba]
    if missing:
        raise FileNotFoundError(f"No probabilities in {proba_dir} for {missing}")
    halflife, chosen, bear = {}, {}, {}
    for a in assets:
        halflife[a], _ = select_halflife(proba[a], excess[a], start=h_start)
        chosen[a], _ = select_jump_penalty(proba[a], excess[a], halflife[a], val_years=val_years)
        bear[a] = final_forecasts(proba[a], halflife[a], chosen[a])["bear"]
    return pd.DataFrame(bear), pd.DataFrame(chosen), pd.Series(halflife)


def evaluate(bear, lam, halflife, E, R, sectors, main_bear, rng):
    char = fchar.asset_table(bear, lam, halflife, E)
    differ, summary, _, _ = fchar.sector_statistics(bear, sectors)
    cond = finf.conditional_inference(bear, E, rng)
    rel = finf.relative_inference(bear, R, sectors)
    cross = finf.cross_section(bear, R, sectors)
    sr01 = pd.Series({a: sharpe_ratio(strategy_01(E[a], bear[a])) for a in bear.columns})
    srbh = E.apply(sharpe_ratio)
    same = (bear == main_bear[bear.columns]).mean()

    summary_row = {
        "Median switches per year": char["Switches per year"].median(),
        "Median bull duration (days)": char["Bull duration"].median(),
        "Median bear duration (days)": char["Bear duration"].median(),
        "Median bear share (%)": char["Bear share (%)"].median(),
        "Median days equal to 11/5 (%)": 100 * same.median(),
        "Median sector differs from LargeCap (%)": 100 * differ.median(),
        "All sectors agree (%)": 100 * (summary["All sectors bullish"] + summary["All sectors bearish"]),
        "Higher return after bull (of 22)": int((cond["Diff"] > 0).sum()),
        "Higher return after bull: sectors (of 10)": int((cond.loc[sectors, "Diff"] > 0).sum()),
        "Return diff. significant, Holm (of 22)": int((cond["p Holm"] < 0.05).sum()),
        "Higher vol after bear (of 22)": int((cond["Vol diff"] > 0).sum()),
        "Vol diff. significant, Holm (of 22)": int(((cond["Vol p Holm"] < 0.05) & (cond["Vol diff"] > 0)).sum()),
        "Vol diff. significant, Holm: sectors (of 10)": int(
            ((cond.loc[sectors, "Vol p Holm"] < 0.05) & (cond.loc[sectors, "Vol diff"] > 0)).sum()),
        "Median vol after bull (%)": char["Bull vol (%)"].median(),
        "Median vol after bear (%)": char["Bear vol (%)"].median(),
        "Higher relative return after bull (of 10)": int((rel["Diff"] > 0).sum()),
        "Relative diff. significant, Holm (of 10)": int((rel["p Holm"] < 0.05).sum()),
        "Cross-sectional spread (bp/day)": cross["Spread (bp/day)"],
        "Cross-sectional spread p-value": cross["p"],
        "0/1 Sharpe > buy-and-hold (of 22)": int((sr01 > srbh).sum()),
        "Median Sharpe diff. 0/1 - B&H": (sr01 - srbh).median(),
    }
    detail = {"characteristics": char, "differ": differ, "sector_summary": summary,
              "conditional": cond, "relative": rel, "cross": cross,
              "sharpe_01": sr01, "sharpe_bh": srbh, "same_as_main": same}
    return pd.Series(summary_row), detail


def latex(table, specs):
    fmt = {
        "Median switches per year": "{:.1f}", "Median bull duration (days)": "{:.0f}",
        "Median bear duration (days)": "{:.0f}", "Median bear share (%)": "{:.1f}",
        "Median days equal to 11/5 (%)": "{:.1f}", "Median sector differs from LargeCap (%)": "{:.1f}",
        "All sectors agree (%)": "{:.1f}", "Median vol after bull (%)": "{:.1f}",
        "Median vol after bear (%)": "{:.1f}", "Cross-sectional spread (bp/day)": "{:.2f}",
        "Cross-sectional spread p-value": "{:.3f}", "Median Sharpe diff. 0/1 - B&H": "{:+.2f}",
    }
    lines = [" & ".join(["Training/validation (years)"] + list(specs)) + r" \\", r"\midrule"]
    for row, vals in table.iterrows():
        f = fmt.get(row, "{:.0f}")
        lines.append(" & ".join([row.replace("%", r"\%").replace("&", r"\&")]
                                + [f.format(v) for v in vals]) + r" \\")
    return "\n".join(lines) + "\n"


def main():
    bear_main, E, R, sectors = finf.load()
    assets = list(bear_main.columns)
    from src.data import load_processed
    _, excess, _, _ = load_processed()
    days = bear_main.index

    specs = sys.argv[1:] or [s for s in SPECS if s != "5/5" or SPECS[s]["proba_dir"].exists()]
    rows, details = {}, {}
    for s in specs:
        bear, lam, h = build_forecasts(assets, excess, **SPECS[s])
        bear = bear.loc[days, assets].astype(bool)
        lam = lam.loc[config.TEST_START:config.TEST_END, assets]
        if s == "11/5":   # must reproduce the saved main forecasts
            assert bear.equals(bear_main), "11/5 does not reproduce regime_forecasts.pkl"
        rng = np.random.default_rng(config.RANDOM_STATE)
        rows[s], details[s] = evaluate(bear, lam, h[assets], E, R, sectors, bear_main, rng)
        details[s].update(bear=bear, jump_penalty=lam, halflife=h)
        print(f"{s} done", flush=True)

    table = pd.DataFrame(rows)
    pd.to_pickle({"table": table, "details": details}, OUT_FILE)
    TABLE_FILE.write_text(latex(table, specs))
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(table.round(3))
    print("Saved", OUT_FILE, "and", TABLE_FILE)


if __name__ == "__main__":
    main()
