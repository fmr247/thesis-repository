"""
Smoothing robustness (Stage 1): the regime forecasts without probability smoothing (h = 0)
for all 22 return series, with the jump penalty chosen at each refit date in the main
specification (lambda is not reselected). Same test period and measures as
"Evaluating the regime forecasts" (2_Prediction/forecast_characteristics.py,
4_Evaluation/forecast_inference.py). Added after results, 2026-12-10.

Output: results/smoothing_h0.pkl and the numbers printed next to the main specification.

Run from the project folder:  python 2_Prediction/smoothing_h0.py
"""
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
for p in [PROJECT, PROJECT / "2_Prediction", PROJECT / "4_Evaluation"]:
    sys.path.insert(0, str(p))

import numpy as np
import pandas as pd

from src import config
from src.prediction import load_forecasts, final_forecasts
import forecast_characteristics as fchar
import forecast_inference as finf


def summarise(bear, lam, halflife, E, R, sectors):
    char = fchar.asset_table(bear, lam, halflife, E)
    differ, summary, _, _ = fchar.sector_statistics(bear, sectors)
    cond = finf.conditional_inference(bear, E, np.random.default_rng(config.RANDOM_STATE))
    cross = finf.cross_section(bear, R, sectors)
    sig = (cond["Vol p Holm"] < 0.05) & (cond["Vol diff"] > 0)
    row = pd.Series({
        "Median switches per year": char["Switches per year"].median(),
        "Median sector differs from LargeCap (%)": 100 * differ.median(),
        "Median vol after bull (%)": char["Bull vol (%)"].median(),
        "Median vol after bear (%)": char["Bear vol (%)"].median(),
        "Vol significantly higher after bear, Holm (of 22)": int(sig.sum()),
        "  of which sectors (of 10)": int(sig[sectors].sum()),
        "Days with both bull and bear sectors (%)": 100 * cross["Mixed days"] / cross["Trading days"],
        "Spread bull - bear sectors (bp/day)": cross["Spread (bp/day)"],
        "Spread p-value": cross["p"],
    })
    return row, {"characteristics": char, "differ": differ, "conditional": cond, "cross": cross}


def main():
    bear_main, E, R, sectors = finf.load()
    assets = list(bear_main.columns)
    fc = pd.read_pickle(config.REGIME_FORECASTS_FILE)
    lam_main = fc["jump_penalty"][assets]
    proba = load_forecasts(assets)

    # h = 0, lambda as chosen in the main specification
    bear_h0 = pd.DataFrame({a: final_forecasts(proba[a], 0, lam_main[a])["bear"] for a in assets})
    bear_h0 = bear_h0.loc[bear_main.index, assets].astype(bool)
    # check: the same construction with the chosen h reproduces the main forecasts
    check = pd.DataFrame({a: final_forecasts(proba[a], fc["halflife"][a], lam_main[a])["bear"] for a in assets})
    assert check.loc[bear_main.index, assets].astype(bool).equals(bear_main)

    lam = lam_main.loc[config.TEST_START:config.TEST_END]
    rows, details = {}, {}
    for name, bear, h in [("Main (chosen h)", bear_main, fc["halflife"][assets]),
                          ("h = 0", bear_h0, pd.Series(0, index=assets))]:
        rows[name], details[name] = summarise(bear, lam, h, E, R, sectors)
    table = pd.DataFrame(rows)
    pd.to_pickle({"table": table, "details": details, "bear_h0": bear_h0},
                 config.RESULTS_DIR / "smoothing_h0.pkl")
    with pd.option_context("display.width", 200):
        print(table.round(3))


if __name__ == "__main__":
    main()
