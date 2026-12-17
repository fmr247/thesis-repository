"""
common_sector_forecast.py
=========================
design_choices.md, Section 12.27: portfolio B, the sector universe (21 assets)
in which all 10 sectors get the S&P 500's regime forecast. Compared with
A (aggregate universe, 12 assets, Section 12.2) and C (main, own sector
forecasts). The LW tests are run by 4_Evaluation/ledoit_wolf_tests.py.

Run from the project folder:
    python 5_Extensions/scripts/common_sector_forecast.py
Writes results/common_sector_forecast.pkl.
"""

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pandas as pd

from src import config
from src.data import load_processed
from src.regimes import load_labels
from src.portfolios import run_portfolio, regime_mu, performance

OUT_FILE = config.RESULTS_DIR / "common_sector_forecast.pkl"
MODELS = ["EW", "MinVar", "MV"]
BENCH = config.BENCHMARK


def main():
    returns, excess, rf, category = load_processed()
    forecasts = pd.read_pickle(config.REGIME_FORECASTS_FILE)
    main_res = pd.read_pickle(config.PORTFOLIO_RESULTS_FILE)
    ext = pd.read_pickle(config.RESULTS_DIR / "extensions.pkl")
    test_days = excess.loc[config.TEST_START:config.TEST_END].index
    bear = forecasts["bear"]

    assets21 = [a for a in excess.columns if a not in config.EXCLUDE_ASSETS and a != BENCH]
    sectors = [a for a in assets21 if category[a] == "Sector"]
    assert len(sectors) == 10 and len(assets21) == 21

    # --- Forecasts of B: every sector gets the S&P 500's bear forecast ----------
    bear_B = bear.copy()
    for s in sectors:
        bear_B[s] = bear[BENCH]

    # --- MV: sector returns conditional on the S&P 500's jump model labels ------
    jm_labels, _ = load_labels(assets21 + [BENCH])
    chosen = forecasts["jump_penalty"][assets21 + [BENCH]]
    labels_B = {a: jm_labels[BENCH] if a in sectors else jm_labels[a] for a in assets21}
    chosen_B = chosen[assets21].copy()
    for s in sectors:
        chosen_B[s] = chosen[BENCH]
    mu_B = regime_mu(labels_B, excess[assets21], chosen_B)

    # Check: the main mu (own labels) reproduces the main portfolio's inputs for the 11 others.
    mu_C = regime_mu({a: jm_labels[a] for a in assets21}, excess[assets21], chosen[assets21])
    others = [a for a in assets21 if a not in sectors]
    assert np.allclose(mu_B[0][others], mu_C[0][others]) and np.allclose(mu_B[1][others], mu_C[1][others])

    # --- Backtests -------------------------------------------------------------
    res = pd.read_pickle(OUT_FILE) if OUT_FILE.exists() else {}
    for m in MODELS:
        name = f"{m} (JM-XGB)"
        key = ("B", m)
        if key not in res:
            print("Running", key, flush=True)
            res[key] = run_portfolio(name, returns[assets21], excess[assets21], rf, test_days,
                                     bear=bear_B, mu_regime=mu_B, min_bull=config.MIN_BULL_ASSETS)
            pd.to_pickle(res, OUT_FILE)

    # Check: the same call with the original forecasts reproduces C (main).
    chk = run_portfolio("EW (JM-XGB)", returns[assets21], excess[assets21], rf, test_days,
                        bear=bear, min_bull=config.MIN_BULL_ASSETS)
    assert (chk["weights"] - main_res[("EW (JM-XGB)", False)]["weights"]).abs().max().max() < 1e-9

    # --- Tables ----------------------------------------------------------------
    port = {}
    for m in MODELS:
        port[(m, "A: aggregate")] = ext[("12 assets", False, f"{m} (JM-XGB)")]
        port[(m, "B: common sector forecast")] = res[("B", m)]
        port[(m, "C: own sector forecasts")] = main_res[(f"{m} (JM-XGB)", False)]

    def extra(r):
        w = r["weights"]
        large_cap = w[BENCH] if BENCH in w.columns else w[sectors].sum(axis=1)
        return pd.Series({"Large-cap weight": large_cap.mean(),
                          "Cash days": (w.sum(axis=1) < 1e-9).mean()})

    table = pd.DataFrame({k: pd.concat([performance(v), extra(v)]) for k, v in port.items()}).T

    periods = {"2007–2023": (config.TEST_START, "2023-12-31"),
               "2024–2026": (config.POST_SHU_START, config.TEST_END)}
    sub = {}
    for k, v in port.items():
        for p, (s, e) in periods.items():
            sub[k + (p,)] = performance({x: y.loc[s:e] for x, y in v.items()})[["Sharpe", "MDD"]]
    sub = pd.DataFrame(sub).T

    res["table"] = table
    res["subperiods"] = sub
    pd.to_pickle(res, OUT_FILE)

    pd.set_option("display.width", 200)
    print(table.round(3).to_string())
    print(sub.unstack(level=2).round(3).to_string())


if __name__ == "__main__":
    main()
