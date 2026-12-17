"""
HMM portfolios: the seven portfolios of Chapter 6 (3_Allocation/03_portfolios.ipynb) with the
regime forecasts of the univariate Gaussian HMM (design_choices.md, Section 12.10) in place of
JM-XGB. Added after results (descriptive).

- Forecasts: one 2-state HMM per return series (22 series), walk-forward as in
  2_Prediction/02c_hmm.ipynb; bear on day d if the raw one-day-ahead P(bear) > 0.5.
  Fitted here if results/hmm_univariate/ does not hold them yet (resumable).
- Portfolios: EW, MinVar and MV in the aggregate (12 assets, S&P 500) and sector
  (21 assets) universes, and grouped EW on the sector universe. Same settings as the JM-XGB
  portfolios (gammas, cash rule, costs, covariance).
- MV: mu = the average excess return on the training-window days the HMM (Viterbi) assigned to
  the forecast regime, floored at config.MU_BEAR_FLOOR in bear: the same rule as for JM-XGB,
  with the HMM labels in place of the jump-model labels.
- The JM-XGB portfolios are read from results/portfolios/universes.pkl if it exists, else run
  here with the same code, so the two sets are directly comparable.

Output: results/hmm_univariate/portfolios.pkl and the performance table printed.

Run from the project folder:  python 3_Allocation/hmm_portfolios.py
"""
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import pandas as pd

from src import config
from src.data import load_processed
from src.hmm import run_walk_forward, load_results, NO_PENALTY
from src.regimes import load_labels
from src.portfolios import run_portfolio, run_grouped_ew, regime_mu, performance

MODELS = ["EW", "MinVar", "MV"]
ORDER = [("EW", "Aggregate"), ("EW", "Sector"), ("EW", "Sector (grouped)"),
         ("MinVar", "Aggregate"), ("MinVar", "Sector"),
         ("MV", "Aggregate"), ("MV", "Sector")]


def run_seven(bear, mu_regime, returns, excess, rf, days, universes, assets21, sectors, label):
    """The seven portfolios of Chapter 6 for one set of regime forecasts."""
    out = {}
    for u, (a, min_bull) in universes.items():
        for m in MODELS:
            # The name selects the regime-based rule; the forecasts are those passed in `bear`.
            out[(u, m)] = run_portfolio(f"{m} (JM-XGB)", returns[a], excess[a], rf, days,
                                        bear=bear, mu_regime=mu_regime, min_bull=min_bull)
            print(f"{label:6s} {u:9s} {m:6s}: done", flush=True)
    out[("Sector (grouped)", "EW")] = run_grouped_ew(
        returns[assets21], excess[assets21], rf, days, bear=bear,
        is_sector=[a in sectors for a in assets21], min_bull=config.MIN_BULL_ASSETS_AGGREGATE)
    print(f"{label:6s} Sector (grouped) EW: done", flush=True)
    return out


def main():
    returns, excess, rf, category = load_processed()
    assets21 = [a for a in excess.columns if a not in config.EXCLUDE_ASSETS and a != config.BENCHMARK]
    assets12 = [config.BENCHMARK] + [a for a in assets21 if category[a] != "Sector"]
    sectors = [a for a in assets21 if category[a] == "Sector"]
    universes = {"Aggregate": (assets12, config.MIN_BULL_ASSETS_AGGREGATE),
                 "Sector": (assets21, config.MIN_BULL_ASSETS)}
    all_assets = sorted(set(assets21) | set(assets12))
    days = excess.loc[config.TEST_START:config.TEST_END].index

    # --- 1. HMM forecasts ----------------------------------------------------------------
    run_walk_forward(returns, all_assets, n_jobs=4)
    proba, hmm_labels, _ = load_results(all_assets)
    hmm_proba = pd.DataFrame({a: proba[a][NO_PENALTY].reindex(days) for a in all_assets})
    assert hmm_proba.notna().all().all(), "HMM forecasts missing on test days"
    hmm_bear = hmm_proba.gt(0.5)

    # MV: regime means from the HMM's Viterbi labels (one "penalty" column, NO_PENALTY).
    refits = hmm_labels[all_assets[0]].columns.get_level_values("refit").unique()
    chosen = pd.DataFrame(NO_PENALTY, index=refits, columns=all_assets)
    hmm_mu = regime_mu(hmm_labels, excess[all_assets], chosen)

    # --- 2. Portfolios ----------------------------------------------------------------------
    hmm = run_seven(hmm_bear, hmm_mu, returns, excess, rf, days, universes, assets21, sectors, "HMM")

    if config.UNIVERSE_RESULTS_FILE.exists():
        jm = pd.read_pickle(config.UNIVERSE_RESULTS_FILE)["backtests"]
        print("JM-XGB portfolios read from", config.UNIVERSE_RESULTS_FILE)
    else:
        fc = pd.read_pickle(config.REGIME_FORECASTS_FILE)
        jm_labels, _ = load_labels(all_assets)
        jm_mu = regime_mu(jm_labels, excess[all_assets], fc["jump_penalty"][all_assets])
        jm = run_seven(fc["bear"], jm_mu, returns, excess, rf, days, universes, assets21, sectors, "JM-XGB")
    jm_bear = pd.read_pickle(config.REGIME_FORECASTS_FILE)["bear"].loc[days, all_assets]

    # --- 3. Tables --------------------------------------------------------------------------
    rows = {}
    for m, u in ORDER:
        for model, res in [("HMM", hmm), ("JM-XGB", jm)]:
            p = performance(res[(u, m)])
            cash = 1 - res[(u, m)]["weights"].sum(axis=1)
            rows[(m, u, model)] = {"Ann. excess return (%)": 100 * p["Return"],
                                   "Ann. vol. (%)": 100 * p["Volatility"],
                                   "Sharpe": p["Sharpe"], "Max. DD (%)": 100 * p["MDD"],
                                   "Turnover": p["Turnover"], "Avg. cash (%)": 100 * cash.mean()}
    table = pd.DataFrame(rows).T
    table.index.names = ["Portfolio", "Universe", "Forecasts"]

    def switches_per_year(b):
        return (b.astype(int).diff().abs() == 1).sum() / (len(b) / config.TRADING_DAYS)

    forecasts = pd.DataFrame({
        "Bear share, HMM": hmm_bear.mean(), "Bear share, JM-XGB": jm_bear.mean(),
        "Switches/yr, HMM": switches_per_year(hmm_bear), "Switches/yr, JM-XGB": switches_per_year(jm_bear),
        "Agreement": hmm_bear.eq(jm_bear).mean(),
    })

    out = config.HMM_DIR / "portfolios.pkl"
    pd.to_pickle({"backtests": {"HMM": hmm, "JM-XGB": jm}, "table": table, "forecasts": forecasts,
                  "bear": hmm_bear, "proba": hmm_proba, "mu_regime": hmm_mu}, out)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(forecasts.round(2))
        print(table.round(3))
    print("Saved to", out)


if __name__ == "__main__":
    main()
