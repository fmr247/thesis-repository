"""
regimes.py
==========
Regime identification with the statistical jump model (Nystrup, Lindström &
Madsen, 2020a), as implemented in the `jumpmodels` package (Shu et al., 2025).

The steps, in the order they are used in 01_regimes.ipynb:

1. refit_dates          the dates on which the models are re-trained (1 Jan, 1 Jul)
2. training_window      the 11 years of data before a refit date
3. preprocess           clip and standardise, fitted on the training window only
4. fit_jump_model       fit one jump model, states sorted so 0 = bull, 1 = bear
5. fit_window           steps 2-4 for one asset, one refit date and one penalty
6. walk_forward_asset   all refit dates and penalties for one asset
7. run_walk_forward     all assets, saved to results/jm_labels/ (resumable)

What is saved: for each asset, refit date and jump penalty, the in-sample
regime labels of the model fitted on that training window. These labels are
the TARGETS of XGBoost in 02_xgboost.ipynb. They are never used as forecasts
themselves: a label on day t is only known after the whole window is fitted.
"""

import re

import numpy as np
import pandas as pd
from jumpmodels.jump import JumpModel
from jumpmodels.preprocess import DataClipperStd, StandardScalerPD

from src import config
from src.features import jm_features


# =============================================================================
# 1. Refit dates
# =============================================================================
def refit_dates(start=config.FIRST_FORECAST, end=config.TEST_END, months=config.REFIT_MONTHS):
    """
    The dates on which the models are re-trained: 1 January and 1 July.

    The first refit date is the first forecast date (2002-01-01). The model
    fitted on a refit date is used until the next refit date.
    """
    # freq="6MS": every 6 months, at the start of the month (MS = month start).
    return pd.date_range(start, end, freq=f"{months}MS")


# =============================================================================
# 2. Training window
# =============================================================================
def training_window(refit_date, years=config.TRAIN_YEARS):
    """
    First and last day of the training window for a refit date.

    The window is the years BEFORE the refit date. The refit date itself
    is not included, so the model only uses data known at the time.
    Example: refit 2002-01-01 -> training window 1991-01-01 to 2001-12-31.
    """
    start = refit_date - pd.DateOffset(years=years)
    end = refit_date - pd.Timedelta(days=1)
    return start, end


# =============================================================================
# 3. Preprocessing
# =============================================================================
def preprocess(X):
    """
    Clip each feature at mean +/- 3 standard deviations, then standardise to
    mean 0 and standard deviation 1 (design_choices.md, Section 3.3).

    Both steps are fitted on X itself, i.e. on the training window only. The
    jump model measures distances between days, so all features must be on the
    same scale; otherwise the feature with the largest numbers would dominate.
    """
    clipped = DataClipperStd(mul=config.CLIP_STD).fit_transform(X)
    return StandardScalerPD().fit_transform(clipped)


# =============================================================================
# 4. Fit one jump model
# =============================================================================
def fit_jump_model(X, exret, jump_penalty):
    """
    Fit a 2-state jump model on the preprocessed features X (one row per day):

        minimise  sum_t ||x_t - theta_{s_t}||^2 / 2  +  jump_penalty * (number of switches)

    i.e. k-means with a cost on switching state. jump_penalty (lambda) sets how
    persistent the regimes are: 0 = ordinary k-means, large = few long regimes.
    The best of JM_N_INIT starts is kept. `.labels_` of the fitted model:
    0 = bull (highest cumulative excess return `exret`), 1 = bear.
    """
    model = JumpModel(
        n_components=config.N_STATES,
        jump_penalty=jump_penalty,
        cont=False,
        n_init=config.JM_N_INIT,
        max_iter=config.JM_MAX_ITER,
        tol=config.JM_TOL,
        random_state=config.RANDOM_STATE,
    )
    return model.fit(X, ret_ser=exret, sort_by="cumret")


# =============================================================================
# 5. One asset, one refit date, one penalty
# =============================================================================
def fit_window(features, exret, refit_date, jump_penalty, train_years=config.TRAIN_YEARS):
    """
    Fit the jump model on the training window before `refit_date`.
    `train_years` is the length of the training window (8 in the robustness
    check of design_choices.md, Section 11).

    Returns
    -------
    labels : Series or None
        The in-sample label of each day in the training window (0 = bull,
        1 = bear). None if the asset has less than 90 % of a full training
        window (config.MIN_TRAIN_DAYS for 11 years) with features in the window.
    info : dict
        Summary of the fit (number of days, share of bear days, number of
        regime switches, average excess return in each state).
    """
    start, end = training_window(refit_date, years=train_years)
    min_days = int(0.9 * train_years * config.TRADING_DAYS)   # = config.MIN_TRAIN_DAYS for 11 years

    # Days in the window on which all features exist.
    X = features.loc[start:end].dropna()
    if len(X) < min_days:
        return None, {"n_days": len(X)}

    model = fit_jump_model(preprocess(X), exret.loc[X.index], jump_penalty)
    labels = model.labels_.astype(int)

    # Average excess return in each state, annualised.
    r = exret.loc[X.index]
    info = {
        "n_days": len(X),
        "bear_share": labels.mean(),
        "n_switches": int((labels.diff() != 0).sum() - 1),   # first diff is NaN, not a switch
        "ret_bull": r[labels == 0].mean() * config.TRADING_DAYS,
        "ret_bear": r[labels == 1].mean() * config.TRADING_DAYS,
        "objective": model.val_,
    }
    return labels, info


# =============================================================================
# 6. One asset, all refit dates and penalties
# =============================================================================
def walk_forward_asset(asset, features, exret, dates=None, jump_penalties=config.JUMP_PENALTIES,
                       train_years=config.TRAIN_YEARS):
    """
    Fit the jump model for one asset on every refit date and every penalty.

    Parameters
    ----------
    asset : str
        Asset name (selects the jump model features, see features.jm_features).
    features : DataFrame
        All 8 return features of the asset (features.return_features).
    exret : Series
        Daily excess returns of the asset.

    Returns
    -------
    labels : DataFrame
        Dates as rows. Columns are (refit date, jump penalty). Each column holds
        the labels of one fitted model on its training window, and is empty
        (<NA>) outside the window.
    summary : DataFrame
        One row per fit with the information from fit_window.
    """
    if dates is None:
        dates = refit_dates()
    X_all = jm_features(features, asset)

    columns, rows = {}, []
    for refit in dates:
        for lam in jump_penalties:
            labels, info = fit_window(X_all, exret, refit, lam, train_years)
            rows.append({"asset": asset, "refit": refit, "jump_penalty": lam, **info})
            if labels is not None:
                columns[(refit, lam)] = labels

    labels = pd.DataFrame(columns, index=exret.index).astype("Int8")   # Int8 allows <NA>
    labels.columns.names = ["refit", "jump_penalty"]
    return labels, pd.DataFrame(rows)


# =============================================================================
# 7. All assets, saved to disk
# =============================================================================
def label_file(asset, out_dir=config.JM_LABELS_DIR):
    """File name for an asset, e.g. 'S&P 500' -> results/jm_labels/S_P_500.pkl."""
    return out_dir / (re.sub(r"[^A-Za-z0-9]+", "_", asset) + ".pkl")


def run_walk_forward(features, excess, assets, out_dir=config.JM_LABELS_DIR, n_jobs=1,
                     train_years=config.TRAIN_YEARS):
    """
    Run walk_forward_asset for every asset and save the result of each asset
    to its own file as soon as it is done.

    Assets that already have a file are skipped. If the run is interrupted,
    calling the function again continues where it stopped. Delete the files in
    `out_dir` to start over (e.g. after changing the features or settings).

    n_jobs > 1 fits several assets at the same time, one per processor core.
    train_years is the length of the training window (Section 11: 8 instead of 11).
    """
    from joblib import Parallel, delayed

    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [a for a in assets if not label_file(a, out_dir).exists()]
    print(f"{len(assets) - len(todo)} assets already done, {len(todo)} to fit.")

    def run_one(asset):
        labels, summary = walk_forward_asset(asset, features[asset], excess[asset],
                                             train_years=train_years)
        pd.to_pickle({"labels": labels, "summary": summary}, label_file(asset, out_dir))
        return asset

    # verbose=10 prints a line each time an asset is finished.
    Parallel(n_jobs=n_jobs, verbose=10)(delayed(run_one)(a) for a in todo)


def load_labels(assets, in_dir=config.JM_LABELS_DIR):
    """
    Load the saved results.

    Returns
    -------
    labels : dict
        asset name -> DataFrame of labels (see walk_forward_asset).
    summary : DataFrame
        One row per fit, all assets.
    """
    labels, summaries = {}, []
    for asset in assets:
        saved = pd.read_pickle(label_file(asset, in_dir))
        labels[asset] = saved["labels"]
        summaries.append(saved["summary"])
    return labels, pd.concat(summaries, ignore_index=True)
