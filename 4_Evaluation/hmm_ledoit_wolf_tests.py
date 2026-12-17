"""
hmm_ledoit_wolf_tests.py
========================
Ledoit & Wolf (2008) Sharpe ratio difference tests for the HMM portfolios
(3_Allocation/hmm_portfolios.py), with the same method and settings as
4_Evaluation/ledoit_wolf_tests.py. Added after results (descriptive).

Comparisons, 2007-01-03 to 2026-09-30, as Shu et al. (no mandate):
  - "HMM vs JM-XGB": each of the seven Chapter 6 portfolios with HMM forecasts minus the same
    portfolio with JM-XGB forecasts;
  - "HMM: sectors vs S&P 500": with HMM forecasts, the sector universe minus the aggregate
    universe for EW, MinVar and MV, and grouped EW minus aggregate EW (as Figure 6.1).
Comparisons already in the results file are not recomputed.

Run from the project folder (after 3_Allocation/hmm_portfolios.py):
    python 4_Evaluation/hmm_ledoit_wolf_tests.py
Writes results/sharpe_tests/hmm_ledoit_wolf.pkl.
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
from src.evaluation import sharpe_difference_test

OUT_FILE = config.RESULTS_DIR / "sharpe_tests" / "hmm_ledoit_wolf.pkl"
ORDER = [("EW", "Aggregate"), ("EW", "Sector"), ("EW", "Sector (grouped)"),
         ("MinVar", "Aggregate"), ("MinVar", "Sector"),
         ("MV", "Aggregate"), ("MV", "Sector")]


def comparisons():
    bt = pd.read_pickle(config.HMM_DIR / "portfolios.pkl")["backtests"]
    hmm, jm = bt["HMM"], bt["JM-XGB"]
    out = {}
    for m, u in ORDER:
        out[("HMM vs JM-XGB", f"{m}, {u.lower()}")] = (hmm[(u, m)]["excess"], jm[(u, m)]["excess"])
    for m, u in [("EW", "Sector"), ("EW", "Sector (grouped)"), ("MinVar", "Sector"), ("MV", "Sector")]:
        label = "Grouped EW" if u == "Sector (grouped)" else m
        out[("HMM: sectors vs S&P 500", label)] = (hmm[(u, m)]["excess"], hmm[("Aggregate", m)]["excess"])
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


if __name__ == "__main__":
    done = pd.read_pickle(OUT_FILE) if OUT_FILE.exists() else None
    keys = [k for k in comparisons() if done is None or k not in done["tests"].index]
    print("To compute:", keys, flush=True)
    if not keys:
        print("All comparisons are already saved; nothing to compute.")
        raise SystemExit(0)
    with Pool(max(1, min(len(keys), int(os.environ.get("N_WORKERS", 4))))) as pool:
        out = pool.map(run, keys)
    table = pd.DataFrame([r for r, _ in out]).set_index(["Comparison", "Model"])
    coverage = pd.DataFrame([c for _, c in out])
    coverage.index = table.index
    if done is not None:
        table = pd.concat([done["tests"], table])
        coverage = pd.concat([done["coverage"], coverage])
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({"tests": table, "coverage": coverage,
                  "settings": {"M": config.BOOTSTRAP_SAMPLES, "K": config.CALIBRATION_SAMPLES,
                               "M (calibration)": config.CALIBRATION_BOOT_SAMPLES,
                               "block grid": config.BOOTSTRAP_BLOCK_GRID,
                               "residual block": config.CALIBRATION_RESIDUAL_BLOCK,
                               "seed": config.RANDOM_STATE}},
                 OUT_FILE)
    pd.set_option("display.width", 200)
    print(table.round(3).to_string())
