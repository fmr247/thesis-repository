"""
Jump-penalty robustness (Stage 1): at each refit date, use the grid value one step below or
one step above the lambda chosen in the main specification, for all 22 return series. At the
ends of the grid the endpoint is kept (0 stays 0 in the lower variant, 100 stays 100 in the
higher). The XGBoost probabilities of the neighbouring lambda (results/xgb_proba), the asset's
chosen h and the 0.5 threshold are used. Same measures as the h = 0 check (2_Prediction/smoothing_h0.py).
Added after results, 2026-12-10.

Output: results/lambda_neighbours.pkl and a table with the main specification, h = 0,
lower lambda and higher lambda.

Run from the project folder:  python 2_Prediction/lambda_neighbours.py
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
import forecast_inference as finf
from smoothing_h0 import summarise

GRID = np.array(config.JUMP_PENALTIES)


def shift(lam, step):
    """Move each chosen penalty `step` places along the grid, staying at the ends."""
    idx = np.abs(lam.to_numpy()[..., None] - GRID).argmin(axis=-1)
    assert np.allclose(GRID[idx], lam.to_numpy()), "a chosen penalty is not on the grid"
    return pd.DataFrame(GRID[np.clip(idx + step, 0, len(GRID) - 1)], index=lam.index, columns=lam.columns)


def main():
    bear_main, E, R, sectors = finf.load()
    assets = list(bear_main.columns)
    fc = pd.read_pickle(config.REGIME_FORECASTS_FILE)
    lam_main, h = fc["jump_penalty"][assets], fc["halflife"][assets]
    proba = load_forecasts(assets)
    days = bear_main.index

    def forecasts(lam, halflife):
        b = pd.DataFrame({a: final_forecasts(proba[a], halflife[a], lam[a])["bear"] for a in assets})
        return b.loc[days, assets].astype(bool)

    assert forecasts(lam_main, h).equals(bear_main)
    zero = pd.Series(0, index=assets)
    variants = {
        "Main": (lam_main, h),
        "h = 0": (lam_main, zero),
        "Lower λ": (shift(lam_main, -1), h),
        "Higher λ": (shift(lam_main, +1), h),
    }

    rows, details = {}, {}
    for name, (lam, hl) in variants.items():
        bear = forecasts(lam, hl)
        lam_test = lam.loc[config.TEST_START:config.TEST_END]
        rows[name], details[name] = summarise(bear, lam_test, hl, E, R, sectors)
        changed = (lam != lam_main).to_numpy()
        rows[name]["Asset-refits with another λ than main (%)"] = 100 * changed.mean()
        rows[name]["  sectors (%)"] = 100 * (lam[sectors] != lam_main[sectors]).to_numpy().mean()
        rows[name]["Days with another forecast than main (median, %)"] = 100 * (bear != bear_main).mean().median()
        details[name]["bear"], details[name]["jump_penalty"] = bear, lam
        print(name, "done", flush=True)

    table = pd.DataFrame(rows)
    pd.to_pickle({"table": table, "details": details}, config.RESULTS_DIR / "lambda_neighbours.pkl")
    with pd.option_context("display.width", 200):
        print(table.round(3))


if __name__ == "__main__":
    main()
