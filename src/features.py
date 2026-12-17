"""
features.py
===========
Features for the regime models.

Return features (Shu et al., 2025, Table 2), computed per asset on daily
EXCESS returns:

    Feature                                    Half-lives (trading days)
    Log downside deviation                     5, 21
    EWM average excess return                  5, 10, 21
    EWM Sortino ratio (average / downside dev.) 5, 10, 21

That is 2 + 3 + 3 = 8 features per asset.

The jump model uses all 8, except for AggBond, Treasury and Gold, where the two
downside deviation features are left out (Shu et al., footnote 13).
XGBoost uses all 8 for every asset (plus the macro features, added later).

All features are BACKWARD-LOOKING: the value on day t only uses returns up to
and including day t. They can therefore be computed once on the full sample.
Clipping and standardisation, which DO depend on the data they are fitted on,
are not done here, but inside each training window (src/regimes.py).

Macro features (Shu et al., Table 3) are common to all assets and used by
XGBoost only. See macro_features() at the bottom of this file.
"""

import numpy as np
import pandas as pd

from src import config
from src.data import fetch_fred_series


# =============================================================================
#  Building blocks: EWM mean and downside deviation
# =============================================================================
def ewm_mean(r, halflife):
    """
    Exponentially weighted moving average.

    The weight of an observation k days ago is proportional to 0.5 ** (k / halflife):
    yesterday counts almost fully, an observation `halflife` days ago counts half,
    2 x halflife days ago a quarter, and so on.
    """
    return r.ewm(halflife=halflife).mean()


def downside_deviation(r, halflife):
    """
    EWM downside deviation: sqrt( EWM average of min(r, 0)^2 ).

    Only negative returns count; positive returns are set to 0. It measures
    how large the recent LOSSES have been, ignoring the gains.
    """
    negative = np.minimum(r, 0.0)          # positive returns -> 0
    return np.sqrt(ewm_mean(negative ** 2, halflife))


# =============================================================================
# Return features for one asset: 8 features total
# =============================================================================
def return_features(exret):
    """
    The 8 return features of Shu et al. (Table 2) for one asset.

    Parameters
    ----------
    exret : Series
        Daily excess returns of one asset (date index).

    Returns
    -------
    DataFrame
        One column per feature, same date index as `exret`:
            DD_log_5, DD_log_21          log downside deviation
            ret_5, ret_10, ret_21        EWM average excess return
            sortino_5, sortino_10, sortino_21
    """
    # Only use the days on which the asset has a return, so that missing
    # days at the start do not affect the averages.
    r = exret.dropna()
    feats = {}

    # 1. Log downside deviation (half-lives 5 and 21).
    #    The log makes the feature more symmetric: downside deviation is always positive and jumps a lot in crises.
    for hl in config.DD_HALFLIVES:
        feats[f"DD_log_{hl}"] = np.log(downside_deviation(r, hl))

    # 2. EWM average excess return (half-lives 5, 10 and 21).
    for hl in config.RET_HALFLIVES:
        feats[f"ret_{hl}"] = ewm_mean(r, hl)

    # 3. EWM Sortino ratio = average return / downside deviation, both with the
    #    same half-life. (Downside deviation with half-life 10 is used here, even
    #    though it is not a feature on its own.)
    for hl in config.SORTINO_HALFLIVES:
        feats[f"sortino_{hl}"] = ewm_mean(r, hl) / downside_deviation(r, hl)

    features = pd.DataFrame(feats)

    # In the very first days, all returns may be positive, so the downside
    # deviation is exactly 0: log(0) = -inf and x / 0 = inf. These values are
    # not meaningful and are set to missing (NaN).
    features = features.replace([np.inf, -np.inf], np.nan)

    # Put the features back on the full date index of the input (NaN on days
    # without a return), so all assets have the same dates.
    return features.reindex(exret.index)


# =============================================================================
# All assets
# =============================================================================
def all_return_features(excess):
    """
    Return features for every asset.

    Parameters
    ----------
    excess : DataFrame
        Daily excess returns, one column per asset.

    Returns
    -------
    dict
        asset name -> DataFrame with that asset's 8 features.
    """
    return {asset: return_features(excess[asset]) for asset in excess.columns}


def jm_features(features, asset):
    """
    The features the jump model uses for one asset.

    For the assets in config.JM_EXCLUDE_DD (AggBond, Treasury, Gold), the
    downside deviation features are dropped (Shu et al., footnote 13).
    """
    if asset in config.JM_EXCLUDE_DD:
        return features.drop(columns=[c for c in features.columns if c.startswith("DD_log")])
    return features


# =============================================================================
# Macro features (Shu et al., Table 3), used by XGBoost only
# =============================================================================
def align_to_calendar(series, dates, lag=config.MACRO_LAG):
    """
    Put a FRED-based feature on our trading calendar, lagged by `lag` trading days.

    .asof(dates): for each trading day, the latest value on or before that day
    (FRED has no value on e.g. bond-market holidays). .shift(lag) then moves each
    value `lag` trading days forward, so the value used on day t is the value for
    day t-1 (design_choices.md, Section 3.2: publication lag).
    """
    aligned = series.asof(dates)
    aligned.index = dates
    return aligned.shift(lag)


def macro_features(returns):
    """
    The 5 macro features of Shu et al. (Table 3), on the trading days of `returns`.

        Feature           Series            Transformation
        yield_2y_diff     2-year yield      daily difference, EWM half-life 21
        slope_level       10y - 2y yield    level, EWM half-life 10
        slope_diff        10y - 2y yield    daily difference, EWM half-life 21
        vix_logdiff       VIX               daily log difference, EWM half-life 63
        stock_bond_corr   S&P 500, AggBond  rolling 252-day correlation of daily returns

    The four FRED-based features are computed on each series' own dates and then
    aligned to the trading calendar and lagged by one trading day. The
    stock-bond correlation uses our own returns and is not lagged, like the
    return features.

    Parameters
    ----------
    returns : DataFrame
        Daily returns (00_data.ipynb). Its dates define the trading calendar.

    Returns
    -------
    DataFrame
        One column per feature, same date index as `returns`.
    """
    dates = returns.index
    y2 = fetch_fred_series(config.YIELD_2Y_SERIES)
    slope = fetch_fred_series(config.SLOPE_SERIES)
    vix = fetch_fred_series(config.VIX_SERIES)

    feats = {
        # .diff(): today's value minus the previous observation.
        "yield_2y_diff": align_to_calendar(ewm_mean(y2.diff(), 21), dates),
        "slope_level": align_to_calendar(ewm_mean(slope, 10), dates),
        "slope_diff": align_to_calendar(ewm_mean(slope.diff(), 21), dates),
        # Log difference = log(VIX_t / VIX_{t-1}), approximately the percentage change.
        "vix_logdiff": align_to_calendar(ewm_mean(np.log(vix).diff(), 63), dates),
    }

    # Correlation of the last 252 daily returns of stocks and bonds, up to and including day t.
    stock, bond = config.STOCK_BOND_PAIR
    feats["stock_bond_corr"] = returns[stock].rolling(config.STOCK_BOND_WINDOW).corr(returns[bond])

    return pd.DataFrame(feats, index=dates)

# Features of extensions (only relative_strength is reported in the thesis)

# =============================================================================
# Momentum signals (design_choices.md, Section 12.7)
# =============================================================================
def tsmom_bear(excess, window=252):
    """
    Time-series momentum (Moskowitz, Ooi & Pedersen, 2012): bear on day d if the
    cumulative excess return over the `window` trading days up to and including
    day d-1 is negative.

    Returns a DataFrame of booleans (True = bear), same shape as `excess`.
    """
    # Sum of log returns = log of the cumulative return; > 0 means a positive cumulative return.
    cum = np.log1p(excess).rolling(window).sum()
    return (cum <= 0).shift(1, fill_value=False)


def sma_bear(returns, window=200):
    """
    Moving-average rule (cf. Faber, 2007): bear on day d if the total return
    index at the end of day d-1 is at or below its average over the last
    `window` trading days.

    Returns a DataFrame of booleans (True = bear), same shape as `returns`.
    """
    index = (1 + returns.fillna(0)).cumprod()
    sma = index.rolling(window).mean()
    return (index <= sma).shift(1, fill_value=False)


# =============================================================================
# Long relative features (design_choices.md, Section 12.9)
# =============================================================================
def relative_long_features(rel):
    """
    Long-horizon features of one sector's relative return (sector minus S&P 500):
    cumulative relative return over 63, 126 and 252 trading days, and the rolling
    63-day standard deviation of the relative return (tracking error).

    Each value uses returns up to and including day t.
    """
    cum = np.log1p(rel)
    feats = {f"cum_{w}": cum.rolling(w).sum() for w in [63, 126, 252]}
    feats["te_63"] = rel.rolling(63).std()
    return pd.DataFrame(feats)


# =============================================================================
# Relative strength (design_choices.md, Section 12.18)
# =============================================================================
def relative_strength(returns, sectors, benchmark=config.BENCHMARK, window=config.RS_WINDOW):
    """
    Relative strength of each sector (cf. Moskowitz & Grinblatt, 1999):

        RS_{i,t} = sum_{s=t-window+1}^{t} [ ln(1 + r_{i,s}) - ln(1 + r_{S&P500,s}) ],

    the cumulative log return of the sector in excess of the S&P 500 over the
    last `window` trading days, up to and including day t. Total returns are
    used; the risk-free rate cancels in the difference up to a negligible term.

    Like the return features, the value on day t only uses returns up to and
    including day t; forecast_asset (src/prediction.py) lags it by one day.

    Returns
    -------
    DataFrame
        One column per sector, same date index as `returns`. NaN for the first
        `window` - 1 days.
    """
    log_rel = np.log1p(returns[sectors]).sub(np.log1p(returns[benchmark]), axis=0)
    return log_rel.rolling(window).sum()


# =============================================================================
# Oil price feature of the Energy sector (design_choices.md, Section 12.19)
# =============================================================================
def oil_feature(dates, halflife=config.OIL_HALFLIFE, series_id=config.OIL_SERIES):
    """
    The oil price feature of the Energy sector, transformed like the VIX in
    macro_features: the daily log difference of the WTI spot price (FRED
    DCOILWTICO), EWM with `halflife`, computed on FRED's own dates, then aligned
    to the trading calendar and lagged one trading day (align_to_calendar).

    WTI closed at -36.98 USD on 2020-04-20, where the log is not defined. Prices
    at or below 0 are treated as missing, so the log difference on the next
    observation spans 2020-04-17 to 2020-04-21.

    Returns
    -------
    Series named f"oil_logdiff_{halflife}", on `dates`.
    """
    wti = fetch_fred_series(series_id)
    wti = wti[wti > 0]
    feat = align_to_calendar(ewm_mean(np.log(wti).diff(), halflife), dates)
    return feat.rename(f"oil_logdiff_{halflife}")


# =============================================================================
# Core capital goods orders feature of the Industrials sector (Section 12.20)
# =============================================================================
def orders_feature(dates, release=None, lag_months=config.ORDERS_LAG_MONTHS,
                   series_id=config.ORDERS_SERIES):
    """
    The new orders feature of the Industrials sector: year-over-year log growth
    of FRED NEWORDER (monthly, seasonally adjusted, nondefense capital goods
    excluding aircraft),

        orders_yoy_m = ln(NO_m) - ln(NO_{m-12}).

    FRED dates each value on the first day of its reference month m, but it is
    published about four weeks after the end of m. The value of month m is
    therefore used from the first day of month m + `lag_months` (2: e.g. the
    January value from 1 March), then put on the trading calendar with the
    latest available value (no further lag; forecast_asset lags all features
    one day). FRED gives the latest revised values, not those known at the time.

    release : Series, optional
        First publication date of each reference month (index: first day of the
        month), from ALFRED. If given, a value is used from the LATER of month
        m + `lag_months` and its first publication, so that months delayed by
        e.g. government shutdowns are not used before they were published.

    Returns
    -------
    Series named "orders_yoy", on `dates`.
    """
    orders = fetch_fred_series(series_id)
    yoy = np.log(orders).diff(12).dropna()
    known = yoy.index + pd.DateOffset(months=lag_months)        # date from which the value is known
    if release is not None:
        first = pd.to_datetime(release.reindex(yoy.index)).to_numpy()
        known = pd.DatetimeIndex(np.where(pd.isna(first) | (first < known), known, first))
    yoy.index = known
    yoy = yoy.sort_index()
    feat = yoy.asof(dates)
    feat.index = dates
    feat[dates < yoy.index[0]] = np.nan                         # before the first available value
    return feat.rename("orders_yoy")
