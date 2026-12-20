"""
minvar_cash_rule_tests.py
=========================
MinVar with and without the cash rule, under JM-XGB and HMM forecasts (thesis Section 6.5.4 and
Table F.6; design_choices.md, Section 12.10). Added after the main results had been examined;
descriptive, all p-values unadjusted.

Portfolios (2007-01-03 to 2026-09-30, as Shu et al., no mandate): MinVar in the aggregate
(12 assets) and the sector universe (21 assets), everything as in the main specification except
that the cash rule is dropped (min_bull = 0, as the variant "Cash rule: none" of
3_Allocation/04_robustness.ipynb). The forecasts are not re-estimated:
    JM-XGB  results/forecasts/regime_forecasts.pkl
    HMM     the HMM forecasts saved in results/hmm_univariate/portfolios.pkl
            (3_Allocation/hmm_portfolios.py)
The portfolios with the cash rule are the saved main backtests (results/portfolios/universes.pkl
and results/hmm_univariate/portfolios.pkl).

Ledoit & Wolf (2008) tests as in 4_Evaluation/ledoit_wolf_tests.py:
    Panel A  sector minus aggregate, without the cash rule, for JM-XGB and for HMM
             (with the cash rule: results/sharpe_tests/ledoit_wolf.pkl and hmm_ledoit_wolf.pkl)
    Panel B  HMM with minus without the cash rule, in each universe
Comparisons already in the results file are not recomputed.

Run from the project folder (needs the index data, level 2; after 03_portfolios.ipynb and
3_Allocation/hmm_portfolios.py):
    python 4_Evaluation/minvar_cash_rule_tests.py
Writes results/portfolios/minvar_no_cash_rule.pkl (daily backtests, not distributed),
results/sharpe_tests/minvar_cash_rule.pkl and results/aggregated/table_f_6_minvar_cash_rule.csv.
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

import pandas as pd

from src import config
from src.data import load_processed
from src.evaluation import sharpe_difference_test
from src.portfolios import performance, regime_mu, run_portfolio
from src.regimes import load_labels

BACKTEST_FILE = config.PORTFOLIOS_DIR / "minvar_no_cash_rule.pkl"
OUT_FILE = config.RESULTS_DIR / "sharpe_tests" / "minvar_cash_rule.pkl"
TABLE_FILE = config.RESULTS_DIR / "aggregated" / "table_f_6_minvar_cash_rule.csv"
UNIVERSES = ["Aggregate", "Sector"]


def universes(excess, category):
    assets21 = [a for a in excess.columns if a not in config.EXCLUDE_ASSETS and a != config.BENCHMARK]
    assets12 = [config.BENCHMARK] + [a for a in assets21 if category[a] != "Sector"]
    return {"Aggregate": assets12, "Sector": assets21}


def run_backtests():
    """MinVar without the cash rule, both universes, JM-XGB and HMM forecasts."""
    returns, excess, rf, category = load_processed()
    univ = universes(excess, category)
    all_assets = sorted(set(univ["Aggregate"]) | set(univ["Sector"]))
    days = excess.loc[config.TEST_START:config.TEST_END].index

    fc = pd.read_pickle(config.REGIME_FORECASTS_FILE)
    jm_labels, _ = load_labels(all_assets)
    hmm = pd.read_pickle(config.HMM_DIR / "portfolios.pkl")
    inputs = {"JM-XGB": (fc["bear"], regime_mu(jm_labels, excess[all_assets],
                                               fc["jump_penalty"][all_assets])),
              "HMM": (hmm["bear"], hmm["mu_regime"])}
    out = {}
    for model, (bear, mu) in inputs.items():
        for u, a in univ.items():
            # min_bull = 0: never fewer than 0 bull assets, so the cash rule is never triggered.
            out[(model, u)] = run_portfolio("MinVar (JM-XGB)", returns[a], excess[a], rf, days,
                                            bear=bear, mu_regime=mu, min_bull=0)
            print(f"{model:6s} {u:9s} MinVar without the cash rule: done", flush=True)
    pd.to_pickle(out, BACKTEST_FILE)
    return out


def with_cash_rule():
    """The saved MinVar backtests with the cash rule (main specification)."""
    jm = pd.read_pickle(config.UNIVERSE_RESULTS_FILE)["backtests"]
    hmm = pd.read_pickle(config.HMM_DIR / "portfolios.pkl")["backtests"]["HMM"]
    return {("JM-XGB", u): jm[(u, "MinVar")] for u in UNIVERSES} | \
           {("HMM", u): hmm[(u, "MinVar")] for u in UNIVERSES}


def comparisons():
    without = pd.read_pickle(BACKTEST_FILE)
    with_ = with_cash_rule()
    out = {}
    for model in ["JM-XGB", "HMM"]:
        out[("A: sector vs aggregate, without the cash rule", model)] = (
            without[(model, "Sector")]["excess"], without[(model, "Aggregate")]["excess"])
    for u in UNIVERSES:
        out[("B: HMM with vs without the cash rule", u)] = (
            with_[("HMM", u)]["excess"], without[("HMM", u)]["excess"])
    return out


def run(key):
    a, b = comparisons()[key]
    t0 = time.time()
    res = sharpe_difference_test(a, b)           # block length by Algorithm 3.1
    print(f"{key}: b = {res['Block length']}, diff = {res['Difference']:+.3f}, "
          f"p = {res['p-value']:.3f}, {time.time() - t0:.0f}s", flush=True)
    row = {"Comparison": key[0], "Model": key[1],
           "Sharpe": res["Sharpe"], "Sharpe (other)": res["Sharpe (baseline)"],
           "Difference": res["Difference"], "SE (HAC)": res["SE"],
           "LW p-value": res["p-value"], "LW CI low": res["CI low"], "LW CI high": res["CI high"],
           "LW block length": res["Block length"]}
    return row, res["Coverage"].rename(key)


def table_f6(tests):
    """Table F.6: Sharpe ratios (Section 9.4) and the Ledoit-Wolf tests."""
    without = pd.read_pickle(BACKTEST_FILE)
    with_ = with_cash_rule()
    sr = lambda r: performance(r)["Sharpe"]
    lw = pd.read_pickle(config.RESULTS_DIR / "sharpe_tests" / "ledoit_wolf.pkl")["tests"]
    hlw = pd.read_pickle(config.RESULTS_DIR / "sharpe_tests" / "hmm_ledoit_wolf.pkl")["tests"]
    saved = {("JM-XGB", "with"): lw.loc[("Sectors vs S&P 500", "MinVar")],
             ("HMM", "with"): hlw.loc[("HMM: sectors vs S&P 500", "MinVar")],
             ("JM-XGB", "without"): tests.loc[("A: sector vs aggregate, without the cash rule", "JM-XGB")],
             ("HMM", "without"): tests.loc[("A: sector vs aggregate, without the cash rule", "HMM")]}
    rows = []
    for model in ["JM-XGB", "HMM"]:
        for rule in ["with", "without"]:
            bt = with_ if rule == "with" else without
            t = saved[(model, rule)]
            rows.append({"Panel": "A", "Row": f"{model}, {rule} cash rule",
                         "SR first": sr(bt[(model, "Aggregate")]), "SR second": sr(bt[(model, "Sector")]),
                         "Delta SR": t["Difference"], "CI low": t["LW CI low"],
                         "CI high": t["LW CI high"], "p": t["LW p-value"],
                         "Block": t["LW block length"]})
    for u in UNIVERSES:
        t = tests.loc[("B: HMM with vs without the cash rule", u)]
        rows.append({"Panel": "B", "Row": u, "SR first": sr(with_[("HMM", u)]),
                     "SR second": sr(without[("HMM", u)]), "Delta SR": t["Difference"],
                     "CI low": t["LW CI low"], "CI high": t["LW CI high"], "p": t["LW p-value"],
                     "Block": t["LW block length"]})
    # Panel A: SR first = aggregate, SR second = sector; Panel B: SR first = with, second = without.
    return pd.DataFrame(rows).set_index(["Panel", "Row"])


if __name__ == "__main__":
    if not BACKTEST_FILE.exists():
        run_backtests()
    done = pd.read_pickle(OUT_FILE) if OUT_FILE.exists() else None
    keys = [k for k in comparisons() if done is None or k not in done["tests"].index]
    print("To compute:", keys, flush=True)
    if keys:
        with Pool(max(1, min(len(keys), int(os.environ.get("N_WORKERS", 4))))) as pool:
            out = pool.map(run, keys)
        table = pd.DataFrame([r for r, _ in out]).set_index(["Comparison", "Model"])
        coverage = pd.DataFrame([c for _, c in out])
        coverage.index = table.index
        if done is not None:
            table = pd.concat([done["tests"], table])
            coverage = pd.concat([done["coverage"], coverage])
        OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle({"tests": table, "coverage": coverage}, OUT_FILE)
        done = {"tests": table, "coverage": coverage}
    t = table_f6(done["tests"])
    t.to_csv(TABLE_FILE, float_format="%.6f")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(t.round(3))
    print("Saved", OUT_FILE, "and", TABLE_FILE)
