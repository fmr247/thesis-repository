"""
sector_rotation_costs.py
========================
design_choices.md, Section 12.13, supplement (descriptive, no new tests of the
specification): the daily sector rotation (A. EW bull, fully invested) against
EW sectors, daily, before and after transaction costs, and the composition of
the crisis days (at least 8 of the 10 sectors forecast bear).

Reads only saved outputs; no model is re-estimated and no portfolio is re-optimised:
    results/sector_rotation/sector_rotation.pkl   (5_Extensions/15_sector_rotation.ipynb)
    results/portfolios/portfolios.pkl             (3_Allocation/03a_sector_universe_backtests.ipynb)
    results/forecasts/regime_forecasts.pkl
    data/processed/                               (asset excess returns, for the gross returns)

Before costs: the daily excess return is the saved weights times the asset excess
returns, without the cost term of `backtest` (src/portfolios.py). The script checks
that gross return minus 5 bp x turnover equals the saved (net) excess return.

Run from the project folder (needs the index data, level 2):
    python 5_Extensions/scripts/sector_rotation_costs.py
Writes, in results/aggregated/:
    table_6_5_sector_rotation_gross.csv        performance and IR before and after costs
    table_f_3_sector_rotation_by_bearish_sectors.csv  Table F.3: crisis days by number of bear sectors
"""

import sys
from pathlib import Path

# The project folder: the first folder above the working directory that contains src/.
PROJECT_DIR = Path.cwd().resolve()
while not (PROJECT_DIR / "src" / "__init__.py").exists():
    if PROJECT_DIR == PROJECT_DIR.parent:
        raise FileNotFoundError(f"Could not find src/__init__.py above {Path.cwd()}.")
    PROJECT_DIR = PROJECT_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pandas as pd

from src import config
from src.data import load_processed
from src.evaluation import stationary_bootstrap_indices, annual_sharpe

OUT_DIR = config.RESULTS_DIR / "aggregated"
STRATEGY, BENCH = "A. EW bull", "EW sectors, daily"
MAIN = ["EW (JM-XGB)", "MinVar (JM-XGB)", "MV (JM-XGB)"]


def ir_test(a, block_length=config.BOOTSTRAP_BLOCK, n_boot=config.BOOTSTRAP_SAMPLES,
            seed=config.RANDOM_STATE):
    """Bootstrap test of H0: IR = 0, exactly as `ir_test` in 15_sector_rotation.ipynb."""
    x = a.to_numpy()[:, None]
    obs = annual_sharpe(x)[0]
    rng = np.random.default_rng(seed)
    boot = np.array([annual_sharpe(x[stationary_bootstrap_indices(len(x), block_length, rng)])[0]
                     for _ in range(n_boot)])
    return obs, np.mean(np.abs(boot - obs) >= abs(obs))


def measures(ex, turnover=None):
    """Annualised mean, volatility and Sharpe ratio, as `performance` in src/portfolios.py."""
    ret, vol = ex.mean() * config.TRADING_DAYS, ex.std() * np.sqrt(config.TRADING_DAYS)
    out = {"Return": ret, "Volatility": vol, "Sharpe": ret / vol}
    if turnover is not None:
        out["Turnover"] = 0.5 * turnover.mean() * config.TRADING_DAYS   # one-way, as performance()
    return out


def main():
    _, excess, _, category = load_processed()
    test_days = excess.loc[config.TEST_START:config.TEST_END].index
    sectors = [a for a in excess.columns if category[a] == "Sector" and a not in config.EXCLUDE_ASSETS]
    assets21 = [a for a in excess.columns if a not in config.EXCLUDE_ASSETS and a != config.BENCHMARK]
    assert len(sectors) == 10 and len(assets21) == 21

    saved = pd.read_pickle(config.RESULTS_DIR / "sector_rotation" / "sector_rotation.pkl")
    res = saved["results"]
    bear = pd.read_pickle(config.REGIME_FORECASTS_FILE)["bear"].loc[test_days].astype(bool)

    # --- Gross and net daily excess returns -----------------------------------------------
    net, gross, cost = {}, {}, {}
    for k in [STRATEGY, BENCH]:
        r = res[k]
        W = r["weights"]
        assert W.index.equals(test_days) and list(W.columns) == sectors, k
        gross[k] = pd.Series((W.to_numpy() * excess.loc[test_days, sectors].to_numpy()).sum(axis=1),
                             index=test_days)
        cost[k] = config.COST * r["turnover"]
        net[k] = r["excess"]
        assert np.allclose(gross[k] - cost[k], net[k], rtol=0, atol=1e-14), k
        # The net Sharpe ratio must equal the one saved by the notebook.
        assert np.isclose(measures(net[k])["Sharpe"], saved["performance"]["2007–2026"].loc[k, "Sharpe"]), k

    # --- Table 1: performance and IR before and after costs, 2007-2026 --------------------
    rows = {}
    for k in [BENCH, STRATEGY]:
        rows[(k, "After costs")] = measures(net[k], res[k]["turnover"])
        rows[(k, "Before costs")] = measures(gross[k], res[k]["turnover"])
    for label, series in [("After costs", net), ("Before costs", gross)]:
        a = series[STRATEGY] - series[BENCH]
        ir, p = ir_test(a)
        rows[(f"{STRATEGY} − {BENCH}", label)] = {
            "Return": a.mean() * config.TRADING_DAYS,
            "Volatility": a.std() * np.sqrt(config.TRADING_DAYS),   # tracking error
            "Sharpe": ir, "p-value": p}
    perf = pd.DataFrame(rows).T
    perf.index.names = ["Portfolio", "Costs"]
    # The net IR and p-value must equal the saved test of the notebook.
    saved_test = saved["tests"].loc[("2007–2026", "A − EW daily")]
    assert np.isclose(perf.loc[(f"{STRATEGY} − {BENCH}", "After costs"), "Sharpe"], saved_test["IR"])
    assert np.isclose(perf.loc[(f"{STRATEGY} − {BENCH}", "After costs"), "p-value"], saved_test["p-value"])

    # --- Table 2: crisis days by number of bear sectors -----------------------------------
    n_bear = bear[sectors].sum(axis=1)
    crisis = n_bear >= 8
    held = (res[STRATEGY]["weights"] > 0).sum(axis=1)                 # sectors held by A
    cash_rule = (~bear[assets21]).sum(axis=1) < config.MIN_BULL_ASSETS
    # The cash rule sets all risky weights to 0, so the saved main portfolios must be
    # 100 % in cash on exactly the days on which it is active.
    main_res = pd.read_pickle(config.PORTFOLIO_RESULTS_FILE)
    for name in MAIN:
        in_cash = main_res[(name, False)]["weights"].loc[test_days].sum(axis=1) < 1e-12
        assert (in_cash == cash_rule).all(), name

    a_net = net[STRATEGY] - net[BENCH]
    a_gross = gross[STRATEGY] - gross[BENCH]
    groups = {"8": n_bear == 8, "9": n_bear == 9, "10": n_bear == 10,
              "≥ 8 (crisis days)": crisis, "< 8 (other days)": ~crisis,
              "All": pd.Series(True, index=test_days)}
    rows = {}
    for g, m in groups.items():
        h = held[m].unique()
        rows[g] = {
            "Days": int(m.sum()),
            "Share of days": m.mean(),
            "Sectors held by A": int(h[0]) if len(h) == 1 else np.nan,
            "Cash rule active (share of these days)": cash_rule[m].mean(),
            "Active return after costs (sum)": a_net[m].sum(),
            "Active return before costs (sum)": a_gross[m].sum(),
            "Cost difference (sum)": a_net[m].sum() - a_gross[m].sum(),
            "Share of total active return after costs": a_net[m].sum() / a_net.sum(),
        }
    split = pd.DataFrame(rows).T
    split.index.name = "Bear sectors"
    split["Days"] = split["Days"].astype(int)
    split["Sectors held by A"] = split["Sectors held by A"].astype("Int64")
    # The crisis share must equal the saved split of the notebook.
    assert np.isclose(split.loc["≥ 8 (crisis days)", "Share of total active return after costs"],
                      saved["split"].loc[("A − EW daily", "Crisis days"), "Share of total active return"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    perf.to_csv(OUT_DIR / "table_6_5_sector_rotation_gross.csv", float_format="%.6f")
    split.to_csv(OUT_DIR / "table_f_3_sector_rotation_by_bearish_sectors.csv", float_format="%.6f")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(perf.round(3))
        print(split.round(3))
    print("Written to", OUT_DIR)


if __name__ == "__main__":
    main()
