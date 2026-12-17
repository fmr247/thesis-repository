"""
data.py
=======
Load and clean the data. The steps, in the order used in 00_data.ipynb:

1. load_raw_data         read the Bloomberg export
2. remove_us_holidays    drop days on which the NYSE was closed
3. compute_returns       daily returns, with backfilled series chained in
4. fetch_fred_series     a FRED series, downloaded once and saved locally
5. daily_risk_free_rate  annual 3-month yield -> daily risk-free return
6. save_processed /      save the cleaned data, and load it in the later notebooks
   load_processed
"""

import os

import pandas as pd

from src import config

# Shown when a function needs the licensed index data, which are not distributed.
MISSING_DATA = (
    "{path} not found. This step needs the licensed Bloomberg index data, which are not "
    "included in the repository. See data/README.md for the required file and README.md for "
    "the results that can be reproduced without it."
)


# =============================================================================
# 1. Load the raw data
# =============================================================================
def load_raw_data(path=config.RAW_FILE, end_date=config.END_DATE):
    """
    Load the Bloomberg export: three header rows (ticker, category, short name),
    then one row per weekday with the index level of each series.

    Returns the levels (columns named by short name) and the category of each series.
    """
    if not path.exists():
        raise FileNotFoundError(MISSING_DATA.format(path=path))
    header = pd.read_csv(path, header=None, nrows=3, index_col=0)
    levels = pd.read_csv(path, skiprows=[1, 2], index_col=0, parse_dates=True)

    levels.columns = header.loc["short_name"].values   # readable names instead of tickers
    levels.index.name = "date"
    levels = levels.apply(pd.to_numeric, errors="coerce")   # anything that is not a number -> NaN

    category = pd.Series(header.loc["category"].values, index=levels.columns, name="category")
    return levels.loc[:end_date], category


# =============================================================================
# 2. Remove US market holidays
# =============================================================================
def remove_us_holidays(levels, benchmark=config.BENCHMARK):
    """
    Remove every weekday on which the NYSE was closed (official calendar "XNYS"),
    from all series and before returns are computed. A move in a non-US series on
    a US holiday then ends up in the next trading day's return instead of being lost.

    Check: the S&P 500 must be unchanged on exactly these days; otherwise the
    function stops and lists the dates that differ.

    Returns the levels on US trading days and the removed dates.
    """
    import exchange_calendars as xc

    start, end = levels.index[0], levels.index[-1]
    nyse = xc.get_calendar("XNYS", start=start, end=end)   # start set, as the default only goes ~20 years back
    holidays = levels.index.difference(nyse.sessions_in_range(start, end))

    unchanged = levels.index[levels[benchmark].diff() == 0]
    if not holidays.equals(unchanged):
        raise ValueError(
            f"NYSE holidays and days with an unchanged {benchmark} differ.\n"
            f"  NYSE closed, {benchmark} moved: {list(holidays.difference(unchanged).date)}\n"
            f"  NYSE open, {benchmark} unchanged: {list(unchanged.difference(holidays).date)}"
        )

    return levels.drop(holidays), holidays


# =============================================================================
# 3. Returns and backfilling
# =============================================================================
def compute_returns(levels, splices=config.SPLICES):
    """
    Daily simple returns. For each index in `splices`, the returns of its backfill
    series are used until the index has daily data. Splicing on returns means the
    different index levels of the two series do not matter.

    Returns the returns (backfill columns removed) and the date each spliced
    index takes over.
    """
    # fill_method=None: a missing price gives a missing return, not a false 0.
    returns_raw = levels.pct_change(fill_method=None)
    returns = returns_raw.drop(columns=[backfill for backfill, _ in splices.values()])

    switch_dates = {}
    for main, (backfill, start) in splices.items():
        main_ret = returns_raw[main].loc[start:]
        switch = main_ret.first_valid_index()   # first day with a return for the main index
        back_ret = returns_raw[backfill].loc[: switch - pd.Timedelta(days=1)]
        returns[main] = pd.concat([back_ret, main_ret.loc[switch:]])
        switch_dates[main] = switch

    # The first day has no previous day, so it has no returns.
    return returns.iloc[1:], pd.Series(switch_dates, name="switch date")


# =============================================================================
# 4. FRED series
# =============================================================================
def fetch_fred_series(series_id, key_file=config.FRED_KEY_FILE, cache_dir=config.FRED_DIR):
    """
    A daily FRED series. Downloaded the first time and saved to
    data/raw/fred/<series_id>.csv; after that the saved copy is used, so every
    run uses the same data. Delete the file to download again.

    The API key is read from the environment variable FRED_API_KEY or, if that
    is not set, from `key_file`.
    """
    cache_file = cache_dir / f"{series_id}.csv"

    if cache_file.exists():
        s = pd.read_csv(cache_file, index_col=0, parse_dates=True).iloc[:, 0]
    else:
        from fredapi import Fred

        api_key = os.environ.get(config.FRED_KEY_ENV)
        if not api_key:
            if not key_file.exists():
                raise FileNotFoundError(
                    f"{cache_file} not found and no FRED API key: set the environment variable "
                    f"{config.FRED_KEY_ENV} (free key from https://fred.stlouisfed.org) to download it.")
            api_key = key_file.read_text().strip()
        s = Fred(api_key=api_key).get_series(series_id)
        cache_dir.mkdir(parents=True, exist_ok=True)
        s.rename(series_id).to_frame().to_csv(cache_file)

    s.index.name = "date"
    return s.dropna().rename(series_id)


# =============================================================================
# 5. Risk-free rate
# =============================================================================
def daily_risk_free_rate(dates, series_id=config.RISK_FREE_RATE):
    """
    Daily risk-free return: yesterday's 3-month yield (percent per year) as a daily decimal,

        rf_t = y_{t-1} / 100 / 252
    """
    # .asof: the latest yield on or before each day (FRED has gaps); never a future value.
    y = fetch_fred_series(series_id).asof(dates)
    y.index = dates

    # .shift(1) = yesterday's yield; .bfill() fills the first day, which has no yesterday.
    rf = (y / 100 / config.TRADING_DAYS).shift(1).bfill()
    return rf.rename("rf")


# =============================================================================
# 6. Save and load the processed data
# =============================================================================
def save_processed(returns, excess, rf, category, out_dir=config.PROCESSED_DIR):
    """Save the cleaned data as .pkl, which keeps it exactly as in Python."""
    out_dir.mkdir(parents=True, exist_ok=True)
    returns.to_pickle(out_dir / "returns.pkl")
    excess.to_pickle(out_dir / "excess_returns.pkl")
    rf.to_pickle(out_dir / "rf.pkl")
    category.to_pickle(out_dir / "category.pkl")


def load_processed(in_dir=config.PROCESSED_DIR):
    """Load the data saved by 00_data.ipynb: returns, excess, rf, category."""
    if not (in_dir / "returns.pkl").exists():
        raise FileNotFoundError(MISSING_DATA.format(path=in_dir / "returns.pkl")
                                + " Run 0_Data/00_data.ipynb first if you have the data.")
    return (
        pd.read_pickle(in_dir / "returns.pkl"),
        pd.read_pickle(in_dir / "excess_returns.pkl"),
        pd.read_pickle(in_dir / "rf.pkl"),
        pd.read_pickle(in_dir / "category.pkl"),
    )
