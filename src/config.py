"""
config.py
=========
All settings for the project, collected in one place.

Every notebook imports this file with `from src import config` and reads the
settings as e.g. `config.TRAIN_YEARS`. Change a value here, and it changes in
all notebooks. The choices are documented in design_choices.md.

This file contains no functions, only settings. It is ordered as follows:
    1. Paths in the project
    2. Settings shared by all notebooks
    3. 00_data.ipynb        - data, backfilling, risk-free rate
    4. 01_regimes.ipynb     - return features and the jump model
    5. 02_xgboost.ipynb     - macro features and XGBoost
    6. 03_portfolios.ipynb  - portfolios, benchmarks and evaluation (main analysis: the
                              aggregate universe of 12 assets vs the sector universe of 21)
    7. Extra analyses       - pilots and the HMM benchmark (design_choices.md, Section 12)
"""

from pathlib import Path

# =============================================================================
# Paths in the project
# =============================================================================
# __file__ is the path of this file: <project>/src/config.py.
# .parent is the folder it lies in (src), and .parent again is the project
# folder. The paths below therefore work no matter which notebook imports
# this file, and on any computer.
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Data
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"                          # original data; never changed by the code
RAW_FILE = RAW_DIR / "asset_data.csv"               # Bloomberg index levels (licensed, not distributed; see data/README.md)
FRED_DIR = RAW_DIR / "fred"                         # local copies of FRED series
PROCESSED_DIR = DATA_DIR / "processed"              # cleaned data, written by 00_data.ipynb

# Results of the main pipeline, one folder per notebook output
RESULTS_DIR = PROJECT_DIR / "results"
JM_LABELS_DIR = RESULTS_DIR / "jm_labels"           # jump model labels, written by 01_regimes.ipynb
XGB_PROBA_DIR = RESULTS_DIR / "xgb_proba"           # XGBoost bear probabilities, written by 02_xgboost.ipynb
FORECASTS_DIR = RESULTS_DIR / "forecasts"           # chosen regime forecasts, written by 02_xgboost.ipynb
PORTFOLIOS_DIR = RESULTS_DIR / "portfolios"         # backtests of the portfolios
REGIME_FORECASTS_FILE = FORECASTS_DIR / "regime_forecasts.pkl"   # input to 03_portfolios.ipynb
# Sector-universe backtests (21 assets) with and without regime forecasts, written by
# 3_Allocation/03a_sector_universe_backtests.ipynb and read by 4_Evaluation and 5_Extensions.
# Not distributed (daily backtests); regenerate with the notebook.
PORTFOLIO_RESULTS_FILE = PORTFOLIOS_DIR / "portfolios.pkl"
# Main analysis of Chapter 6: the aggregate universe (12 assets) vs the sector universe
# (21 assets), both with regime forecasts, written by 3_Allocation/03_portfolios.ipynb.
# Not distributed (daily backtests); regenerate with the notebook.
UNIVERSE_RESULTS_FILE = PORTFOLIOS_DIR / "universes.pkl"

# Results of the extra analyses (design_choices.md, Section 12). Only HMM_DIR and RS_DIR belong
# to analyses reported in the thesis; the other folders are referenced by functions in src/
# that are kept unchanged but not used in this repository.
RELATIVE_DIR = RESULTS_DIR / "relative"             # pilot of Section 12.5
RELATIVE_LONG_DIR = RESULTS_DIR / "relative_long"   # pilot of Section 12.9
HMM_DIR = RESULTS_DIR / "hmm_univariate"            # sector HMM benchmark of Section 12.10
BL_RP_DIR = RESULTS_DIR / "bl_rp"                   # Black-Litterman and risk parity, Sections 12.11-12.12
RS_DIR = RESULTS_DIR / "relative_strength"          # XGBoost with relative strength, Section 12.18
RS_ALL_DIR = RESULTS_DIR / "relative_strength_all"  # the same with RS for all 21 assets, Section 12.18
OIL_DIR = RESULTS_DIR / "energy_oil"                # Energy XGBoost with the oil price, Section 12.19
ORDERS_DIR = RESULTS_DIR / "industrials_orders"     # Industrials XGBoost with core capex orders, Section 12.20

# The FRED API key is only needed to download a FRED series that is not in data/raw/fred/
# (VIXCLS, see data/README.md). It is read from the environment variable FRED_API_KEY;
# if that is not set, from this file (outside the repository).
FRED_KEY_ENV = "FRED_API_KEY"
FRED_KEY_FILE = Path.home() / "Desktop" / "fredapi.txt"

# =============================================================================
# Settings shared by all notebooks
# =============================================================================
TRADING_DAYS = 252              # trading days per year, used to annualise
END_DATE = "2026-09-30"         # last date used from the raw data
RANDOM_STATE = 0                # seed of all random elements (jump model, XGBoost, HMM, bootstrap)

# Walk-forward setup (design_choices.md, Section 6)
TRAIN_YEARS = 11                # rolling training window
VAL_YEARS = 5                   # validation window used to select the jump penalty
REFIT_MONTHS = 6                # models are re-trained every six months (1 Jan and 1 Jul)

FIRST_FORECAST = "2002-01-01"   # first forecast = start of the first validation window
TEST_START = "2007-01-01"       # first day of the out-of-sample test period
TEST_END = END_DATE             # last day of the out-of-sample test period

# Sub-period after the end of the sample in Shu et al. (2025), reported separately.
POST_SHU_START = "2024-01-01"

# A refit is skipped if the asset has less than 90 % of a full training window.
MIN_TRAIN_DAYS = int(0.9 * TRAIN_YEARS * TRADING_DAYS)

# Short names used in the tables and figures of the thesis (Table "Asset universe").
# The data keep the full names; use e.g. df.rename(columns=ABBREVIATIONS) for output.
ABBREVIATIONS = {
    "Consumer Discretionary": "ConsDisc",
    "Consumer Staples": "ConsStap",
    "Energy": "Energy",
    "Financials": "Financials",
    "Health Care": "HealthCare",
    "Industrials": "Industrials",
    "Information Technology": "InfoTech",
    "Materials": "Materials",
    "Communication Services": "CommServ",
    "Utilities": "Utilities",
    "MidCap": "MidCap",
    "SmallCap": "SmallCap",
    "EAFE": "EAFE",
    "EM": "EM",
    "AggBond": "AggBond",
    "Treasury": "Treasury",
    "HighYield": "HighYield",
    "Corporate": "Corporate",
    "REIT": "REIT",
    "Commodity": "Commodity",
    "Gold": "Gold",
    "S&P 500": "LargeCap",
}

# =============================================================================
# 0. Used in 00_data.ipynb: data and backfilling (design_choices.md, Section 2)
# =============================================================================
# The S&P 500 total return index is used as benchmark
BENCHMARK = "S&P 500"

# Backfilling: main index -> (backfill series, first date with daily data for the main index).
# Before that date, the returns of the backfill series are used.
SPLICES = {
    "MidCap":    ("MidCap (pre-1991)",    "1991-07-01"),
    "EAFE":      ("EAFE (pre-1999)",      "1999-01-01"),
    "EM":        ("EM (pre-1999)",        "1999-01-01"),
    "Treasury":  ("Treasury (pre-1994)",  "1994-03-02"),
    "HighYield": ("HighYield (pre-1999)", "1999-01-04"),
    "REIT":      ("REIT (pre-1992)",      "1992-01-03"),
}

# Assets that are not modelled (see design_choices.md, Section 2).
EXCLUDE_ASSETS = ["Real Estate"]

# FRED series ID of the risk-free rate (US 3-month Treasury yield, in percent per year).
RISK_FREE_RATE = "DGS3MO" 

# =============================================================================
# 1. Used in 01_regimes.ipynb: return features and the jump model
# =============================================================================
# Return features (design_choices.md, Section 3; Shu et al., Table 2).
# Half-lives in trading days of the exponentially weighted return features.
DD_HALFLIVES = [5, 21]          # log downside deviation
RET_HALFLIVES = [5, 10, 21]     # average excess return
SORTINO_HALFLIVES = [5, 10, 21] # Sortino ratio

# Features are clipped at mean +/- CLIP_STD standard deviations (design_choices.md, Section 3.3).
CLIP_STD = 3.0

# Jump model (design_choices.md, Section 4)
N_STATES = 2                # bull and bear

# Estimation settings. These equal the jumpmodels defaults, but are fixed here
# so a new package version cannot change the results.
JM_N_INIT = 10              # k-means++ initialisations; the best fit is kept
JM_MAX_ITER = 1000          # maximum iterations of the coordinate descent
JM_TOL = 1e-8               # stop when the objective improves less than this

# Jump penalty grid: 0 plus 9 values evenly spaced on a log scale from 1 to 100.
# 10 ** (k / 4) for k = 0, ..., 8 gives 1, 1.78, 3.16, 5.62, 10, 17.8, 31.6, 56.2, 100.
JUMP_PENALTIES = [0.0] + [10 ** (k / 4) for k in range(9)]

# Downside deviation features are excluded from the jump model for these assets
# (Shu et al., footnote 13).
JM_EXCLUDE_DD = ["AggBond", "Treasury", "Gold"]

# =============================================================================
# 2. Used in 02_xgboost.ipynb: macro features and XGBoost
# =============================================================================
# Macro features (design_choices.md, Section 3.2; Shu et al., Table 3), used by XGBoost only.
YIELD_2Y_SERIES = "DGS2"                # 2-year Treasury yield (percent)
SLOPE_SERIES = "T10Y2Y"                 # 10-year minus 2-year Treasury yield (percentage points)
VIX_SERIES = "VIXCLS"                   # CBOE VIX, daily close
MACRO_LAG = 1                           # FRED-based features are lagged by one trading day
STOCK_BOND_WINDOW = TRADING_DAYS        # rolling window (trading days) of the stock-bond correlation
STOCK_BOND_PAIR = ("S&P 500", "AggBond")

# XGBoost (design_choices.md, Section 5)
XGB_N_JOBS = 1                       # threads per XGBoost model; assets are run in parallel instead, so 1 CPU per model
SMOOTHING_HALFLIVES = [0, 2, 4, 8]   # half-lives (days) of the probability smoothing

# =============================================================================
# 3. Used in 03_portfolios.ipynb: portfolios, benchmarks and evaluation
# =============================================================================
COST = 0.0005                  # one-way transaction cost: 5 bp per unit of turnover

# Portfolio constraints (design_choices.md, Sections 9 and 12.1)
MAX_WEIGHT = 0.40              # maximum weight per asset (Shu et al.)
COV_HALFLIFE = 252             # half-life (days) of the EWM covariance matrix

# Asset classes of the investment mandate (Section 12.1). The sectors are added in the code
# (all assets with category "Sector"), so this lists only the other equities.
OTHER_EQUITIES = ["MidCap", "SmallCap", "EAFE", "EM"]
BONDS = ["AggBond", "Treasury", "HighYield", "Corporate"]
ALTERNATIVES = ["REIT", "Commodity", "Gold"]

# Ranges (min, max) of each asset class and of cash, as shares of the portfolio.
MANDATE = {
    "Equities": (0.45, 0.65),
    "Bonds": (0.30, 0.50),
    "Alternatives": (0.00, 0.15),
    "Cash": (0.00, 0.10),
}

# Optimisation (design_choices.md, Section 9)
MU_BULL = 0.001                # daily return forecast of a bull asset in MinVar (10 bp)
MU_BEAR_FLOOR = -0.001         # lower bound on the MV (JM-XGB) forecast of a bear asset
MV_MEAN_HALFLIFE = 5 * TRADING_DAYS   # half-life of the EWM mean in the MV baseline
MIN_BULL_ASSETS = 6            # fewer bull assets than this -> 100 % risk-free (JM-XGB portfolios)
MIN_BULL_ASSETS_AGGREGATE = 4  # the same for the aggregate universe of 12 assets (Shu et al.; Section 12.2)

# gamma_risk, gamma_trade of each optimised portfolio (Shu et al., Sections 4.2-4.3)
GAMMAS = {
    "MinVar": (10.0, 0.0),
    "MinVar (JM-XGB)": (10.0, 1.0),
    "MV": (5.0, 0.0),
    "MV (JM-XGB)": (10.0, 1.0),
    # Extension not reported in the thesis (regimes in the risk estimate)
    "MinVar (JM-XGB risk)": (10.0, 1.0),    # Section 12.4
    "MV (JM-XGB risk)": (10.0, 1.0),        # Section 12.4
}

# Fixed-mix benchmarks (Section 9.3 and 12.1), rebalanced daily.
BENCHMARK_6040 = {
    "S&P 500": 0.10, "MidCap": 0.05, "SmallCap": 0.05, "EAFE": 0.05, "EM": 0.05,
    "REIT": 0.10, "HighYield": 0.10, "Commodity": 0.05, "Gold": 0.05,
    "Treasury": 0.10, "Corporate": 0.10, "AggBond": 0.20,
}
BENCHMARK_STRATEGIC = {          # 55/40/5 within the mandate (not reported in the thesis)
    "S&P 500": 0.30, "MidCap": 0.05, "SmallCap": 0.05, "EAFE": 0.10, "EM": 0.05,
    "AggBond": 0.20, "Treasury": 0.10, "Corporate": 0.05, "HighYield": 0.05,
    "REIT": 0.025, "Gold": 0.025,
}

# Evaluation (design_choices.md, Section 10)
# Sharpe ratio differences: studentized circular block bootstrap of Ledoit & Wolf (2008),
# block length chosen by their Algorithm 3.1 (src/evaluation.py).
BOOTSTRAP_SAMPLES = 10_000     # M, bootstrap samples for the final inference
BOOTSTRAP_BLOCK_GRID = (1, 2, 5, 10, 21, 42, 63)   # candidate block lengths b (days)
CALIBRATION_SAMPLES = 1_000    # K, pseudo series in Algorithm 3.1 (LW: at least 1,000)
CALIBRATION_BOOT_SAMPLES = 499 # M within the calibration (LW's simulation study)
CALIBRATION_RESIDUAL_BLOCK = 5 # mean block length of the stationary bootstrap of VAR residuals (LW)
# Stationary bootstrap, mean block length 21 days (sector rotation IR test; Section 10.2).
BOOTSTRAP_BLOCK = 21

# =============================================================================
# Extra analyses (design_choices.md, Section 12)
# =============================================================================
# Relative signals pilots (Sections 12.5 and 12.9)
RELATIVE_SECTORS = ["Information Technology", "Energy", "Financials", "Utilities"]

# Relative strength feature (Section 12.18): window of the cumulative log return of a sector
# in excess of the S&P 500 (trading days, about six months)
RS_WINDOW = 126

# Oil price feature of the Energy sector (Section 12.19): FRED series and EWM half-life
# (trading days) of its daily log difference. OIL_HALFLIFE_ALT is a sensitivity check.
OIL_SERIES = "DCOILWTICO"      # WTI crude oil spot price, Cushing, USD per barrel
OIL_HALFLIFE = 21
OIL_HALFLIFE_ALT = 63

# Core capital goods orders feature of the Industrials sector (Section 12.20). Monthly; the value
# of month m is used from the first day of month m + ORDERS_LAG_MONTHS (publication lag).
ORDERS_SERIES = "NEWORDER"     # new orders, nondefense capital goods excl. aircraft, SA, USD mn
ORDERS_LAG_MONTHS = 2

# Hidden Markov model benchmark (Section 12.10)
HMM_N_INIT = 10                # random starts; the highest log-likelihood is kept
HMM_MAX_ITER = 1000            # maximum iterations of the EM algorithm
HMM_TOL = 1e-4                 # stop when the log-likelihood improves less than this

# Risk parity (Section 12.12): cyclical coordinate descent
RP_TOL = 1e-10                 # stop when the largest change in y is below this
RP_MAX_ITER = 1000             # maximum number of rounds
