"""
ledoit_wolf_tests.py
====================
Sharpe ratio difference tests with the studentized circular block bootstrap of
Ledoit & Wolf (2008), block length by their Algorithm 3.1, next to the previous
method (stationary bootstrap, not studentized). design_choices.md, Section 10.

The six comparisons, 2007-01-03 to 2026-09-30, as Shu et al. (no mandate):
  - JM-XGB minus baseline for EW, MinVar and MV (21 assets);
  - JM-XGB with the 10 sectors (21 assets) minus JM-XGB with the S&P 500
    (12 assets, design_choices.md 12.2) for EW, MinVar and MV;
  - grouped EW (JM-XGB) on the sector universe (12.15) minus
    EW (JM-XGB) on the 12 assets;
  - (design_choices.md 12.27) for EW, MinVar and MV (JM-XGB),
    B (21 assets, all sectors with the S&P 500 forecast) minus A (12 assets),
    and C (main) minus B.
Comparisons already in the results file are not recomputed.

The backtests are only read, not changed. Run from the project folder:
    python 4_Evaluation/ledoit_wolf_tests.py            # all six, 3 in parallel
Writes results/sharpe_tests/ledoit_wolf.pkl (one row per comparison, with the
calibration coverage of each candidate block length).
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
from src.evaluation import sharpe_difference_test, sharpe_difference_test_stationary

OUT_DIR = config.RESULTS_DIR / "sharpe_tests"
MODELS = ["EW", "MinVar", "MV"]


def comparisons():
    main = pd.read_pickle(config.PORTFOLIO_RESULTS_FILE)
    ext = pd.read_pickle(config.RESULTS_DIR / "extensions.pkl")
    out = {}
    for m in MODELS:
        out[("JM-XGB vs baseline", m)] = (main[(f"{m} (JM-XGB)", False)]["excess"],
                                          main[(m, False)]["excess"])
    for m in MODELS:
        out[("Sectors vs S&P 500", m)] = (main[(f"{m} (JM-XGB)", False)]["excess"],
                                          ext[("12 assets", False, f"{m} (JM-XGB)")]["excess"])
    # Grouped EW (JM-XGB) on the sector universe (Section 12.15) minus
    # EW (JM-XGB) on the aggregate universe (12 assets, Section 12.2).
    grouped = pd.read_pickle(config.RESULTS_DIR / "grouped_ew.pkl")
    out[("Grouped sectors vs S&P 500", "EW")] = (grouped[("Grouped EW (JM-XGB)", False)]["excess"],
                                                 ext[("12 assets", False, "EW (JM-XGB)")]["excess"])
    # Section 12.27: the common sector forecast (B) separates the
    # assets (B - A) from the sector forecasts (C - B). C - A is "Sectors vs S&P 500".
    common_file = config.RESULTS_DIR / "common_sector_forecast.pkl"
    if common_file.exists():
        common = pd.read_pickle(common_file)
        for m in MODELS:
            out[("Common vs S&P 500", m)] = (common[("B", m)]["excess"],
                                             ext[("12 assets", False, f"{m} (JM-XGB)")]["excess"])
        for m in MODELS:
            out[("Sectors vs common", m)] = (main[(f"{m} (JM-XGB)", False)]["excess"],
                                             common[("B", m)]["excess"])
    return out


def run(key):
    a, b = comparisons()[key]
    t0 = time.time()
    old = sharpe_difference_test_stationary(a, b)
    new = sharpe_difference_test(a, b)           # block length by Algorithm 3.1
    print(f"{key}: b = {new['Block length']}, p = {new['p-value']:.3f} "
          f"(old {old['p-value']:.3f}), {time.time() - t0:.0f}s", flush=True)
    row = {"Comparison": key[0], "Model": key[1],
           "Sharpe": new["Sharpe"], "Sharpe (other)": new["Sharpe (baseline)"],
           "Difference": new["Difference"], "SE (HAC)": new["SE"],
           "LW p-value": new["p-value"], "LW CI low": new["CI low"], "LW CI high": new["CI high"],
           "LW block length": new["Block length"],
           "Old difference": old["Difference"], "Old p-value": old["p-value"],
           "Old CI low": old["CI low"], "Old CI high": old["CI high"]}
    return row, new["Coverage"].rename(key)


if __name__ == "__main__":
    # Comparisons already in the results file are kept and not recomputed
    # (delete the file to recompute all).
    old_file = OUT_DIR / "ledoit_wolf.pkl"
    done = pd.read_pickle(old_file) if old_file.exists() else None
    keys = [k for k in comparisons() if done is None or k not in done["tests"].index]
    print("To compute:", keys, flush=True)
    if not keys:
        print("All comparisons are already saved; nothing to compute.")
        raise SystemExit(0)
    with Pool(max(1, min(len(keys), int(os.environ.get("N_WORKERS", 3))))) as pool:
        out = pool.map(run, keys)
    table = pd.DataFrame([r for r, _ in out]).set_index(["Comparison", "Model"])
    coverage = pd.DataFrame([c for _, c in out])
    coverage.index = table.index
    if done is not None:
        table = pd.concat([done["tests"], table])
        coverage = pd.concat([done["coverage"], coverage])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({"tests": table, "coverage": coverage,
                  "settings": {"M": config.BOOTSTRAP_SAMPLES, "K": config.CALIBRATION_SAMPLES,
                               "M (calibration)": config.CALIBRATION_BOOT_SAMPLES,
                               "block grid": config.BOOTSTRAP_BLOCK_GRID,
                               "residual block": config.CALIBRATION_RESIDUAL_BLOCK,
                               "seed": config.RANDOM_STATE}},
                 OUT_DIR / "ledoit_wolf.pkl")
    pd.set_option("display.width", 200)
    print(table.round(3).to_string())
    print(coverage.round(3).to_string())
