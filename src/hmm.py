"""
hmm.py
======
Univariate Gaussian HMM on daily sector total returns (design_choices.md, Section 12.10).

The steps, in the order they are used in 2_Prediction/02c_hmm.ipynb:

1. fit_hmm              fit one 2-state Gaussian HMM, 10 random starts
2. forward_bear         P(bear on the next day), using only data up to today
3. fit_forecast_window  one asset, one refit date: labels and forecasts
4. walk_forward_asset   all refit dates for one asset
5. run_walk_forward     all assets, saved to results/hmm_univariate/ (resumable)

The HMM uses only the total returns: they are its observations and order the states.

Timing is the same as in src/prediction.py: every forecast is stored on the day
of the POSITION (t+1) and uses data up to day t. hmmlearn's predict_proba is
not used for the forecasts: it gives smoothed probabilities, which depend on
later days. The labels from predict (Viterbi) are in-sample and identify the
bull and bear states on each training window.

The per-sector files store the raw forecasts under column 0.0. The notebook
uses the one-day-ahead probabilities directly to classify bull and bear days.
"""

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler

from src import config
from src.regimes import label_file, refit_dates, training_window

NO_PENALTY = 0.0        # the column name standing in for the jump penalty


# =============================================================================
# 1. Fit one HMM
# =============================================================================
def fit_hmm(X):
    """
    Fit a 2-state Gaussian HMM with one mean and variance per state.

    The starts differ in their initial means, two random days of the window.
    hmmlearn's own k-means start would give almost the same start every time.

    Parameters
    ----------
    X : ndarray
        Standardised daily returns, with shape (n_days, 1).

    Returns
    -------
    model : GaussianHMM
        The fit with the highest log-likelihood.
    loglik : float
        Its log-likelihood.
    """
    rng = np.random.default_rng(config.RANDOM_STATE)
    best, best_loglik = None, -np.inf
    for i in range(config.HMM_N_INIT):
        model = GaussianHMM(n_components=config.N_STATES, covariance_type="diag",
                            n_iter=config.HMM_MAX_ITER, tol=config.HMM_TOL,
                            init_params="stc", random_state=config.RANDOM_STATE + i)
        model.means_ = X[rng.choice(len(X), config.N_STATES, replace=False)]
        model.fit(X)
        loglik = model.score(X)
        if loglik > best_loglik:
            best, best_loglik = model, loglik
    return best, best_loglik


# =============================================================================
# 2. Forecasts with the forward algorithm
# =============================================================================
def forward_bear(model, X, bear_state):
    """
    P(bear on day t+1 | returns up to day t) for every row t of X.

    Each step of the forward algorithm uses only row t and the result of the
    previous step, so a forecast cannot depend on later rows.
    """
    emission = norm.logpdf(X, loc=model.means_[:, 0],
                           scale=np.sqrt(model.covars_[:, 0, 0]))
    emission = np.exp(emission - emission.max(axis=1, keepdims=True))   # avoids underflow

    forecast = np.empty(len(X))
    predicted = model.startprob_
    for t in range(len(X)):
        filtered = predicted * emission[t]
        filtered = filtered / filtered.sum()        # P(state on day t | data up to t)
        predicted = filtered @ model.transmat_      # P(state on day t+1 | data up to t)
        forecast[t] = predicted[bear_state]
    return forecast


# =============================================================================
# 3. One asset, one refit date
# =============================================================================
def fit_forecast_window(returns, refit, next_refit):
    """
    Fit the HMM on the training window before `refit` and forecast the positions
    from `refit` until `next_refit`.

    Parameters
    ----------
    returns : Series
        Daily total returns of one sector: the HMM observations, also used to
        order the states. Its index is the trading calendar.
    refit, next_refit : Timestamp

    Returns
    -------
    labels : Series or None
        In-sample Viterbi label of each day of the window (0 = bull, 1 = bear).
    forecast : Series or None
        P(bear), stored on the position days refit <= d < next_refit.
    info : dict
        Summary of the fit.
    """
    start, end = training_window(refit)
    train = returns.loc[start:end].dropna()
    if len(train) < config.MIN_TRAIN_DAYS:
        return None, None, {"n_days": len(train)}

    # Fit the daily return scale on the training window for numerical stability.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train.to_frame())
    model, loglik = fit_hmm(X_train)
    states = model.predict(X_train)

    # Bull is the state with the highest cumulative total return.
    r = train
    bear_state = int(r[states == 0].sum() >= r[states == 1].sum())
    labels = pd.Series((states == bear_state).astype(int), index=train.index)

    # The filter starts at the beginning of the window and runs up to the last
    # position day. Return on day t gives the forecast of the next trading day.
    days = returns.loc[start:next_refit - pd.Timedelta(days=1)].dropna()
    next_day = returns.index.to_series().shift(-1).reindex(days.index)
    forecast = pd.Series(forward_bear(model, scaler.transform(days.to_frame()), bear_state),
                         index=pd.DatetimeIndex(next_day))
    forecast = forecast.loc[(forecast.index >= refit) & (forecast.index < next_refit)]

    info = {
        "n_days": len(train),
        "bear_share": labels.mean(),
        "n_switches": int((labels.diff().abs() == 1).sum()),
        "ret_bull": r[labels == 0].mean() * config.TRADING_DAYS,
        "ret_bear": r[labels == 1].mean() * config.TRADING_DAYS,
        "stay_bull": model.transmat_[1 - bear_state, 1 - bear_state],
        "stay_bear": model.transmat_[bear_state, bear_state],
        "loglik": loglik,
    }
    return labels, forecast, info


# =============================================================================
# 4. One asset, all refit dates
# =============================================================================
def walk_forward_asset(asset, returns, dates=None, end=config.TEST_END):
    """
    Fit the HMM for one asset on every refit date.

    Returns
    -------
    proba : DataFrame
        Position days as rows, one column (NO_PENALTY): the forecast P(bear).
    labels : DataFrame
        Columns (refit date, NO_PENALTY), same layout as the jump model labels.
    summary : DataFrame
        One row per fit.
    """
    if dates is None:
        dates = refit_dates()
    ends = list(dates[1:]) + [pd.Timestamp(end) + pd.Timedelta(days=1)]

    forecasts, columns, rows = [], {}, []
    for refit, next_refit in zip(dates, ends):
        labels, forecast, info = fit_forecast_window(returns, refit, next_refit)
        rows.append({"asset": asset, "refit": refit, **info})
        if labels is not None:
            columns[(refit, NO_PENALTY)] = labels
            forecasts.append(forecast)

    proba = pd.concat(forecasts).to_frame(NO_PENALTY)
    labels = pd.DataFrame(columns, index=returns.index).astype("Int8")
    labels.columns.names = ["refit", "jump_penalty"]
    return proba, labels, pd.DataFrame(rows)


# =============================================================================
# 5. All assets, saved to disk
# =============================================================================
def run_walk_forward(returns, sectors, out_dir=config.HMM_DIR, n_jobs=1):
    """
    Run walk_forward_asset for every sector and save each sector to its own file.
    Sectors that already have a file are skipped, so an interrupted run can be
    continued. `returns` holds the daily total returns, one column per asset.
    """
    from joblib import Parallel, delayed

    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [sector for sector in sectors if not label_file(sector, out_dir).exists()]
    print(f"{len(sectors) - len(todo)} sectors already done, {len(todo)} to fit.")

    def run_one(asset):
        proba, labels, summary = walk_forward_asset(asset, returns[asset])
        pd.to_pickle({"proba": proba, "labels": labels, "summary": summary},
                     label_file(asset, out_dir))
        return asset

    Parallel(n_jobs=n_jobs, verbose=10)(delayed(run_one)(a) for a in todo)


def load_results(assets, in_dir=config.HMM_DIR):
    """Load the saved results: proba and labels as dicts by asset, summary as one DataFrame."""
    saved = {a: pd.read_pickle(label_file(a, in_dir)) for a in assets}
    proba = {a: s["proba"] for a, s in saved.items()}
    labels = {a: s["labels"] for a, s in saved.items()}
    return proba, labels, pd.concat([s["summary"] for s in saved.values()], ignore_index=True)
