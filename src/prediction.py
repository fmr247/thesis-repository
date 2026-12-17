"""
prediction.py
=============
Regime forecasts with XGBoost (Shu et al., 2025), trained on the jump model
labels from src/regimes.py.

The steps, in the order they are used in 02_xgboost.ipynb:

1. xgb_features        the 8 return features of the asset + the 5 macro features
2. fit_predict         one asset, one refit date, one jump penalty
3. forecast_asset      all refit dates and penalties for one asset
4. run_forecasts       all assets, saved to results/xgb_proba/ (resumable)
5. smooth              exponential smoothing of the forecast probabilities
6. strategy_01         the 0/1 strategy: in the asset when bull, risk-free when bear
7. select_halflife     choose the smoothing half-life once per asset (2002-2006)
8. select_jump_penalty choose lambda at every refit date (Shu et al., Algorithm 2)
9. final_forecasts     the forecasts of the chosen lambda, stitched together
10. plot_oos_regimes   figure of the bull/bear forecasts of one asset (also used for the HMM)

Timing (design_choices.md, Section 6): the forecast made at the end of day t
sets the position on day t+1. In this file, every forecast is stored on the
day of the POSITION (t+1), and made with the features of the previous trading
day (t). The model trained on refit date R sets the positions from R until the
next refit date.
"""

import re

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src import config
from src.regimes import refit_dates, training_window


# =============================================================================
# 1. Features
# =============================================================================
def xgb_features(asset_features, macro):
    """
    The XGBoost features of one asset: its 8 return features (all of them, also
    for AggBond, Treasury and Gold) and the 5 macro features. 13 columns.

    No clipping or standardisation: a decision tree only compares a feature
    with thresholds, so rescaling the features does not change its forecasts.
    """
    return pd.concat([asset_features, macro], axis=1)


# =============================================================================
# 2. One asset, one refit date, one penalty
# =============================================================================
def fit_predict(X_prev, labels, refit, next_refit, train_years=config.TRAIN_YEARS):
    """
    Train XGBoost on the training window before `refit` and forecast the
    positions from `refit` until `next_refit`.

    Parameters
    ----------
    X_prev : DataFrame
        Features of the PREVIOUS trading day, stored on each day: row d holds
        the features of day d-1 (X.shift(1)). Training on (X_prev[d], label[d])
        is the same as training on (features on day t, regime on day t+1).
    labels : Series
        Jump model labels of the model fitted on this refit date: 0 = bull,
        1 = bear on the days of the training window, <NA> elsewhere.
    refit, next_refit : Timestamp
        The forecasts cover the days refit <= d < next_refit.

    Returns
    -------
    Series
        Forecast probability of a bear regime, for each position day.
    """
    # Training pairs: days in the training window with a label, and whose previous day also lies in the window.
    start, end = training_window(refit, train_years)    # training window of the model fitted on this refit date
    y = labels.loc[start:end].dropna().astype(int)      # regimes in the training window
    y = y.iloc[1:]                                      # drop the first day
    X_train = X_prev.loc[y.index]

    # Forecast days: from the refit date up to (not including) the next refit date.
    X_test = X_prev.loc[(X_prev.index >= refit) & (X_prev.index < next_refit)]

    # If the jump model found only one regime in the window, XGBoost cannot be trained. 
    # The forecast is then that regime, with probability 1 or 0.
    if y.nunique() == 1:
        return pd.Series(float(y.iloc[0]), index=X_test.index)

    # Train XGBoost on the training window and forecast the position days.
    model = XGBClassifier(random_state=config.RANDOM_STATE, n_jobs=config.XGB_N_JOBS)
    model.fit(X_train, y)
    # predict_proba gives one column per class (0, 1); column 1 is P(bear).
    return pd.Series(model.predict_proba(X_test)[:, 1], index=X_test.index)


def feature_gain(X_prev, labels, refit, train_years=config.TRAIN_YEARS):
    """
    Refit the XGBoost model of `fit_predict` for one refit date and return each
    feature's share of the total gain of all splits (sums to 1). Features never
    used in a split get 0. Returns None if the window has only one regime
    (no model is trained, see fit_predict).
    """
    start, end = training_window(refit, train_years)
    y = labels.loc[start:end].dropna().astype(int).iloc[1:]
    if y.nunique() == 1:
        return None
    model = XGBClassifier(random_state=config.RANDOM_STATE, n_jobs=config.XGB_N_JOBS)
    model.fit(X_prev.loc[y.index], y)
    gain = pd.Series(model.get_booster().get_score(importance_type="total_gain"))
    gain = gain.reindex(X_prev.columns, fill_value=0.0)
    return gain / gain.sum()


# =============================================================================
# 3. One asset, all refit dates and penalties
# =============================================================================
def forecast_asset(X, labels, dates=None, end=config.TEST_END, train_years=config.TRAIN_YEARS):
    """
    Out-of-sample bear probabilities of one asset for every jump penalty.

    Parameters
    ----------
    X : DataFrame
        XGBoost features of the asset (xgb_features), on the trading days.
    labels : DataFrame
        Jump model labels of the asset, columns (refit date, jump penalty)
        (src/regimes.py, load_labels).

    Returns
    -------
    DataFrame
        Position days as rows, one column per jump penalty. Each value is the
        bear probability for that day, forecast by the model of the latest
        refit date on or before it.
    """
    if dates is None:
        dates = refit_dates()
    X_prev = X.shift(1)                     # row d = features of day d-1
    # The last model is used until the end of the sample.
    ends = list(dates[1:]) + [pd.Timestamp(end) + pd.Timedelta(days=1)]
    penalties = labels.columns.get_level_values("jump_penalty").unique()

    proba = {}
    for lam in penalties:
        parts = [fit_predict(X_prev, labels[(refit, lam)], refit, next_refit, train_years)
                 for refit, next_refit in zip(dates, ends)]
        proba[lam] = pd.concat(parts)
    proba = pd.DataFrame(proba)
    proba.columns.name = "jump_penalty"
    return proba


# =============================================================================
# 4. All assets, saved to disk
# =============================================================================
def proba_file(asset, out_dir=config.XGB_PROBA_DIR):
    """File name for an asset, e.g. 'S&P 500' -> results/xgb_proba/S_P_500.pkl."""
    return out_dir / (re.sub(r"[^A-Za-z0-9]+", "_", asset) + ".pkl")


def run_forecasts(features, macro, assets, out_dir=config.XGB_PROBA_DIR, n_jobs=1,
                  labels_dir=config.JM_LABELS_DIR, train_years=config.TRAIN_YEARS, extra=None):
    """
    Run forecast_asset for every asset and save each asset to its own file as
    soon as it is done. Assets that already have a file are skipped, and assets
    without jump model labels are skipped with a message. `labels_dir` is the
    folder of the jump model labels (another folder for Section 12.5), and
    `train_years` the training window (8 in the robustness check of Section 11).
    `extra` (optional): asset name -> DataFrame of additional XGBoost features of
    that asset, added after the macro features (Section 12.18). Assets not in
    `extra` get only the return and macro features.
    """
    from joblib import Parallel, delayed

    from src.regimes import label_file, load_labels

    out_dir.mkdir(parents=True, exist_ok=True)
    missing = [a for a in assets if not label_file(a, labels_dir).exists()]
    if missing:
        print(f"No jump model labels yet for {len(missing)} assets (skipped): {missing}")
    todo = [a for a in assets
            if a not in missing and not proba_file(a, out_dir).exists()]
    print(f"{len(todo)} assets to forecast.")

    def run_one(asset):
        labels, _ = load_labels([asset], labels_dir)
        X = xgb_features(features[asset], macro)
        if extra is not None and asset in extra:
            X = pd.concat([X, extra[asset]], axis=1)
        proba = forecast_asset(X, labels[asset],
                               train_years=train_years)
        proba.to_pickle(proba_file(asset, out_dir))
        return asset

    Parallel(n_jobs=n_jobs, verbose=10)(delayed(run_one)(a) for a in todo)


def load_forecasts(assets, in_dir=config.XGB_PROBA_DIR):
    """asset name -> DataFrame of bear probabilities (see forecast_asset)."""
    return {a: pd.read_pickle(proba_file(a, in_dir)) for a in assets
            if proba_file(a, in_dir).exists()}


# =============================================================================
# 5. Smoothing
# =============================================================================
def smooth(proba, halflife):
    """
    Exponential smoothing of the bear probabilities (Shu et al., footnote 14).

    The smoothed value on day d is a weighted average of the forecasts up to and
    including day d, with weights halving every `halflife` days. It only uses
    past forecasts. halflife = 0 means no smoothing.
    """
    if halflife == 0:
        return proba
    return proba.ewm(halflife=halflife).mean()


# =============================================================================
# 6. The 0/1 strategy
# =============================================================================
def strategy_01(exret, bear, cost=config.COST):
    """
    Daily excess return of the 0/1 strategy (design_choices.md, Section 8).

    Fully invested in the asset on days forecast as bull, in the risk-free asset
    on days forecast as bear. In excess returns, the risk-free days earn 0.

    Parameters
    ----------
    exret : Series
        Daily excess returns of the asset.
    bear : Series
        True on the position days forecast as bear.
    cost : float
        One-way transaction cost per unit of turnover.

    Returns
    -------
    Series
        Daily excess return of the strategy, after transaction costs, on the
        days of `bear`.
    """
    position = (~bear.astype(bool)).astype(float)      # 1 = in the asset, 0 = risk-free
    # Turnover: the change in position from the previous day. The first day
    # counts as buying in from cash if the position is 1.
    turnover = position.diff().abs().fillna(position.iloc[0])
    return position * exret.loc[position.index] - cost * turnover


def sharpe_ratio(r):
    """
    Annualised Sharpe ratio of daily excess returns.

    A strategy that is in the risk-free asset on every day has excess returns of
    exactly 0 and no volatility; its Sharpe ratio is set to 0.
    """
    if r.std() == 0:
        return 0.0
    return r.mean() / r.std() * np.sqrt(config.TRADING_DAYS)


def strategy_returns(proba, exret, halflife, cost=config.COST):
    """
    Daily excess returns of the 0/1 strategy for every jump penalty, over the
    whole forecast period (2002 onwards), with the forecasts smoothed by `halflife`.

    The strategy is computed once on the whole period and then cut into
    validation windows, so the position on the first day of a window continues
    from the day before (no artificial buy-in at the start of each window).
    """
    bear = smooth(proba, halflife) > 0.5
    return pd.DataFrame({lam: strategy_01(exret, bear[lam], cost) for lam in proba.columns})


# =============================================================================
# 7. Choice of the smoothing half-life (once per asset)
# =============================================================================
def select_halflife(proba, exret, halflives=config.SMOOTHING_HALFLIVES,
                    start=config.FIRST_FORECAST, end=config.TEST_START, cost=config.COST):
    """
    Choose the smoothing half-life of one asset on the first validation window
    (design_choices.md, Section 5; Shu et al., footnote 14).

    For each half-life, the Sharpe ratio of the 0/1 strategy over the window
    is computed for every jump penalty and then averaged over the penalties.
    The half-life with the highest average is chosen. The window is
    start <= day < end, i.e. 2002-01-01 to 2006-12-31.

    Returns
    -------
    halflife : int
        The chosen half-life.
    table : DataFrame
        Sharpe ratios: rows = half-lives, columns = jump penalties, plus the average.
    """
    last = pd.Timestamp(end) - pd.Timedelta(days=1)
    table = pd.DataFrame({
        h: strategy_returns(proba, exret, h, cost).loc[start:last].apply(sharpe_ratio)
        for h in halflives
    }).T
    table.index.name = "halflife"
    table["average"] = table.mean(axis=1)
    return int(table["average"].idxmax()), table


# =============================================================================
# 8. Choice of the jump penalty at every refit date (Algorithm 2 - shu)
# =============================================================================
def select_jump_penalty(proba, exret, halflife, dates=None, val_years=config.VAL_YEARS,
                        cost=config.COST):
    """
    Choose the jump penalty of one asset at every refit date of the test period
    (design_choices.md, Section 7; Shu et al., Algorithm 2).

    At each refit date R, the Sharpe ratio of the 0/1 strategy is computed for
    every jump penalty over the validation window R - 5 years <= day < R. The
    penalty with the highest Sharpe ratio is used from R until the next refit
    date. Ties go to the lowest penalty (idxmax returns the first maximum).

    Returns
    -------
    chosen : Series
        The chosen jump penalty for each refit date.
    table : DataFrame
        The validation Sharpe ratios: rows = refit dates, columns = penalties.
    """
    if dates is None:
        dates = refit_dates(start=config.TEST_START)
    strat = strategy_returns(proba, exret, halflife, cost)

    rows = {}
    for refit in dates:
        start = refit - pd.DateOffset(years=val_years)
        last = refit - pd.Timedelta(days=1)
        rows[refit] = strat.loc[start:last].apply(sharpe_ratio)
    table = pd.DataFrame(rows).T
    table.index.name = "refit"
    return table.idxmax(axis=1).rename("jump_penalty"), table


# =============================================================================
# 9. Final forecasts
# =============================================================================
def final_forecasts(proba, halflife, chosen, end=config.TEST_END):
    """
    The out-of-sample forecasts of one asset over the test period: on each day,
    the smoothed bear probability of the jump penalty chosen at the latest
    refit date on or before that day.

    Returns
    -------
    DataFrame
        Columns: proba (smoothed bear probability), bear (True if proba > 0.5)
        and jump_penalty (the penalty in use on that day).
    """
    smoothed = smooth(proba, halflife)
    ends = list(chosen.index[1:]) + [pd.Timestamp(end) + pd.Timedelta(days=1)]

    parts = []
    for (refit, lam), next_refit in zip(chosen.items(), ends):
        days = smoothed.index[(smoothed.index >= refit) & (smoothed.index < next_refit)]
        parts.append(pd.DataFrame({"proba": smoothed.loc[days, lam], "jump_penalty": lam}))
    out = pd.concat(parts)
    out["bear"] = out["proba"] > 0.5
    return out[["proba", "bear", "jump_penalty"]]


# =============================================================================
# 10. Figure: OOS regime forecasts of one asset
# =============================================================================
REGIME_COLORS = {False: "#c9e6d0", True: "#f7cccc"}    # bull: green, bear: red
RETURN_COLOR = "#127b8d"


def plot_oos_regimes(bear, exret, title, path, start=config.TEST_START, end=config.TEST_END):
    """
    Bull and bear forecasts of one asset over the test period, as coloured bands
    behind its cumulative excess return. Two panels, split at the middle year;
    the return is rebased to 1 at the start of each panel (linear scale).
    Used for both JM-XGB (02_xgboost.ipynb) and HMM (02c_hmm.ipynb).

    Parameters
    ----------
    bear : Series of bool
        True on the days forecast as bear, on the trading days of the test period.
    exret : Series
        Daily excess returns of the asset.
    title : str
        Figure title, e.g. the asset's short name.
    path : Path
        Where the PDF is saved.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    start, end = pd.Timestamp(start), pd.Timestamp(end)
    split = pd.Timestamp(year=(start.year + end.year + 1) // 2, month=1, day=1)
    periods = [(start, split), (split, end + pd.Timedelta(days=1))]

    r_all = exret.loc[start:end]
    bear = bear.reindex(r_all.index)
    if bear.isna().any() or r_all.isna().any():
        raise ValueError(f"{title}: the figure requires a forecast and an excess return for every test day.")
    bear = bear.astype(bool)

    with plt.rc_context({"font.family": "serif"}):      # same look whichever notebook calls it
        fig, axes = plt.subplots(2, 1, figsize=(11, 5), layout="constrained")
        fig.suptitle(title)
        for ax, (p_start, p_stop) in zip(axes, periods):
            in_period = (r_all.index >= p_start) & (r_all.index < p_stop)
            r, b = r_all.loc[in_period], bear.loc[in_period]
            cum = (1 + r).cumprod()
            cum = cum / cum.iloc[0]                        # rebased to 1 on the first day of the panel

            # One band per run of equal forecasts, from its first day to the first day of the next run.
            run_id = (b != b.shift()).cumsum()
            edges = list(b.index) + [min(p_stop, end + pd.Timedelta(days=1))]
            for _, run in b.groupby(run_id):
                right = edges[b.index.get_loc(run.index[-1]) + 1]
                ax.axvspan(run.index[0], right, color=REGIME_COLORS[bool(run.iloc[0])], lw=0)

            ax.plot(cum.index, cum, color=RETURN_COLOR, lw=0.9)
            ax.axhline(1, color="grey", lw=0.8, ls="--")
            ax.set_xlim(p_start, min(p_stop, end))
            ax.set_ylabel("Cum. excess return")
            last = min(p_stop - pd.Timedelta(days=1), end)
            ax.set_title(f"{p_start:%b %Y}–{last:%b %Y}", loc="left", fontsize=9)

        axes[0].legend(handles=[
            Line2D([], [], color=RETURN_COLOR, label="Cumulative excess return"),
            Patch(facecolor=REGIME_COLORS[False], label="Bull forecast"),
            Patch(facecolor=REGIME_COLORS[True], label="Bear forecast"),
        ], loc="upper left", fontsize=7, frameon=True)
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
