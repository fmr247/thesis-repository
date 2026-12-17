"""
portfolios.py
=============
Portfolio construction and backtests (Shu et al., 2025, Section 4). The file has
three parts, in the same order as 03_portfolios.ipynb.

As Shu et al. (main results, design_choices.md, Section 9):

1. ewm_covariances       Sigma for every day (EWM, half-life 252 days)
2. MeanVariance          the optimisation of Shu et al., eq. (2)-(4)
3. regime_mu             return forecasts of MV (JM-XGB) from the jump model labels
4. backtest              daily rebalancing with drifting weights and transaction costs
5. run_portfolio         the portfolios of Shu et al., Table 6 (and run_fixed_mix: 60/40)
6. performance           the measures of Shu et al., Table 6

Within the investment mandate (reality check, Section 12.1), switched on with
run_portfolio(..., classes=..., mandate=config.MANDATE):

7. asset_classes         Equities / Bonds / Alternatives for each asset
8. mandate_constraints   the ranges as constraints, added to MeanVariance
9. MandateProjection     the feasible weights closest to given weights (EW within the mandate)

Extensions and robustness (run in 5_Extensions/):

10. regime_vol           regimes in Sigma instead of mu (Section 12.4)
11. rebalance_days       weekly / monthly rebalancing (Section 11)
12. Black-Litterman      around the strategic benchmark (Section 12.11)
13. Risk parity          with regime forecasts (Section 12.12)

Timing (design_choices.md, Section 9.2): the weights for day d are set at the
end of day d-1. They use the regime forecast for day d and estimates of mu and
Sigma from data up to and including day d-1.
"""

import numpy as np
import pandas as pd
import cvxpy as cp

from src import config


# =============================================================================
# 1. Covariance matrices (Sigma)
# =============================================================================
def ewm_covariances(excess, halflife=config.COV_HALFLIFE):
    """
    EWM covariance matrix of daily excess returns on every day.

    Returns
    -------
    ndarray of shape (days, assets, assets)
        Element [t] is the covariance matrix estimated from returns up to and
        including day t (NaN until `halflife` days of data are available).
    """
    cov = excess.ewm(halflife=halflife, min_periods=halflife).cov()
    n = excess.shape[1]
    # pandas returns one block of n rows per date, in date order; check that, then reshape.
    assert list(cov.index.get_level_values(1)[:n]) == list(excess.columns)
    return cov.to_numpy().reshape(len(excess), n, n)


# =============================================================================
# 2. Mean-variance optimisation (Shu et al., eq. 2-4)
# =============================================================================
class MeanVariance:
    """
    maximise   w'mu - gamma_risk * w'Sigma w - gamma_trade * a * ||w - w_pre||_1
    subject to 0 <= w <= max_weight,  sum(w) <= 1
               (with a mandate: asset-class ranges and the cash range)

    The problem is built once with cvxpy Parameters and solved again every day
    with new values of mu, Sigma and w_pre, which is much faster than building
    it anew each time.
    """

    def __init__(self, n, gamma_risk, gamma_trade, classes=None, mandate=None,
                 cost=config.COST, max_weight=config.MAX_WEIGHT):
        self.w = cp.Variable(n)                 # all the risky assets
        self.mu = cp.Parameter(n)
        self.w_pre = cp.Parameter(n)
        # Sigma enters through its Cholesky factor L (Sigma = L L'), since
        # w'Sigma w = ||L'w||^2. This keeps the problem fast to re-solve.
        self.L = cp.Parameter((n, n))            # Cholesky factor of Sigma
        self.ub = cp.Parameter(n)                # upper bound per asset (0 = not available)
        self.max_weight = max_weight

        objective = (self.mu @ self.w                                           # w'μ
                     - gamma_risk * cp.sum_squares(self.L.T @ self.w)           # γ_risk · w'Σw
                     - gamma_trade * cost * cp.norm1(self.w - self.w_pre))      # γ_trade · a · ||w − w_pre||₁
        constraints = [self.w >= 0,         # long-only
                       self.w <= self.ub,   # max weight per asset
                       cp.sum(self.w) <= 1] # L = 1, no leverage
        if mandate is not None:
            constraints += mandate_constraints(self.w, classes, mandate)
        self.problem = cp.Problem(cp.Maximize(objective), constraints)

    def solve(self, mu, sigma, w_pre, available=None):
        self.mu.value = mu
        self.w_pre.value = w_pre
        self.ub.value = self.max_weight * (np.ones(len(mu)) if available is None else available)
        # A tiny ridge keeps the Cholesky factorisation stable.
        self.L.value = np.linalg.cholesky(sigma + 1e-12 * np.eye(len(mu)))
        self.problem.solve(solver=cp.CLARABEL)
        if self.w.value is None:
            raise RuntimeError(f"Optimisation failed: {self.problem.status}")
        # Remove tiny negative values from the solver's rounding.
        return np.clip(self.w.value, 0, None)


# =============================================================================
# 3. Regime-dependent return forecasts (MV JM-XGB)
# =============================================================================
def regime_mu(jm_labels, excess, chosen):
    """
    For every asset and refit date: the average daily excess return on the days
    of the training window that the jump model (with the chosen penalty) labelled
    bull, and the same for bear (Shu et al., Section 4.3).

    Parameters
    ----------
    jm_labels : dict
        asset -> DataFrame of labels, columns (refit date, jump penalty).
    chosen : DataFrame
        The chosen jump penalty, rows = refit dates, columns = assets.

    Returns
    -------
    bull, bear : DataFrame
        Rows = refit dates, columns = assets. The bear values are floored at
        config.MU_BEAR_FLOOR.
    """
    bull, bear = {}, {}
    for a in chosen.columns:
        b, s = {}, {}
        for refit, lam in chosen[a].items():
            labels = jm_labels[a][(refit, lam)].dropna()
            r = excess[a].loc[labels.index]
            b[refit] = r[labels == 0].mean()
            s[refit] = r[labels == 1].mean()
        bull[a], bear[a] = pd.Series(b), pd.Series(s)
    bull, bear = pd.DataFrame(bull), pd.DataFrame(bear)
    # A regime that never occurred in the window has no average: use 0.
    return bull.fillna(0.0), bear.fillna(0.0).clip(lower=config.MU_BEAR_FLOOR)


def window_mu(jm_labels, excess, chosen):
    """
    Section 12.16, step 2': the average daily excess return over ALL days of
    the training window that regime_mu uses (the days labelled by the jump
    model with the chosen penalty), i.e. without conditioning on the regime
    and without a floor. Same layout as one output of regime_mu.
    """
    out = {}
    for a in chosen.columns:
        out[a] = pd.Series({refit: excess[a].loc[jm_labels[a][(refit, lam)].dropna().index].mean()
                            for refit, lam in chosen[a].items()})
    return pd.DataFrame(out).fillna(0.0)


# =============================================================================
# 4. Backtest
# =============================================================================
def backtest(target_weights, returns, excess, rf, days, cost=config.COST, rebalance=None):
    """
    Daily rebalancing with drifting weights and transaction costs.

    Parameters
    ----------
    target_weights : function (day, position, w_pre) -> ndarray
        The weights of the risky assets for `day`, set at the end of the
        previous day. `position` is the row number of `day` in `returns`.
    returns, excess : DataFrame
        Total and excess daily returns of the assets in the portfolio.
    rf : Series
        Daily risk-free return.
    days : DatetimeIndex
        The days of the backtest.
    rebalance : set of days, optional
        If given, the weights are set only on these days and drift in between.

    Returns
    -------
    dict with
        excess    Series, daily excess return after transaction costs
        total     Series, daily total return (excess + risk-free)
        turnover  Series, ||w - w_pre||_1 on each day
        weights   DataFrame, the weights of each day
    """
    R = returns.to_numpy()
    E = excess.to_numpy()
    n = R.shape[1]
    w_pre = np.zeros(n)                       # start from 100 % in the risk-free asset

    out_ex, out_turn, out_w = [], [], []
    for day in days:
        t = returns.index.get_loc(day)
        w = target_weights(day, t, w_pre) if rebalance is None or day in rebalance else w_pre
        turnover = np.abs(w - w_pre).sum()
        out_ex.append(w @ E[t] - cost * turnover)
        out_turn.append(turnover)
        out_w.append(w)

        # Drift: each risky position grows with its return, cash with the risk-free rate.
        risky = w * (1 + R[t])
        cash = (1 - w.sum()) * (1 + rf.iloc[t])
        w_pre = risky / (risky.sum() + cash)

    ex = pd.Series(out_ex, index=days)
    return {
        "excess": ex,
        "total": ex + rf.loc[days],
        "turnover": pd.Series(out_turn, index=days),
        "weights": pd.DataFrame(out_w, index=days, columns=returns.columns),
    }


# =============================================================================
# 5. The portfolios
# =============================================================================
def cash_rule(w, bull, active, min_bull=config.MIN_BULL_ASSETS):
    """
    Shu et al.'s cash rule: 100 % in the risk-free asset if fewer than
    `min_bull` assets are forecast bull (only if `active`).
    """
    if active and bull.sum() < min_bull:
        return np.zeros_like(w)
    return w


def run_portfolio(name, returns, excess, rf, days, bear=None, mu_regime=None,
                  classes=None, mandate=None, min_bull=config.MIN_BULL_ASSETS,
                  vol_regime=None, cost=config.COST, rebalance=None, excluded=None,
                  gammas=None, use_cash_rule=True, cash_bear=None):
    """
    Backtest one of the portfolios of design_choices.md, Section 9.3.

    Parameters
    ----------
    name : str
        "EW", "EW (JM-XGB)", "MinVar", "MinVar (JM-XGB)", "MV" or "MV (JM-XGB)",
        or "MinVar (JM-XGB risk)" / "MV (JM-XGB risk)" (Section 12.4: the
        forecasts enter only through the volatilities in Sigma).
    returns, excess : DataFrame
        Total and excess returns of the portfolio assets (the 21 assets).
    bear : DataFrame, optional
        True on the days an asset is forecast bear (JM-XGB portfolios).
    mu_regime : (bull, bear) DataFrames, optional
        Output of regime_mu (MV (JM-XGB)).
    classes, mandate : optional
        Asset classes (asset_classes) and config.MANDATE, to run the portfolio
        within the investment mandate (design_choices.md, Section 12.1).
    min_bull : int
        Cash rule: 100 % risk-free if fewer assets than this are forecast bull.
        6 for the 21 assets, 4 for Shu et al.'s 12 assets (Section 12.2).
    vol_regime : (bull, bear) DataFrames, optional
        Output of regime_vol (the "risk" portfolios of Section 12.4).
    cost, rebalance : optional
        Transaction cost and rebalancing days (robustness, Section 11).
    excluded : dict asset -> date, optional
        Assets with weight 0 before the date (robustness, Section 11).
    gammas : (gamma_risk, gamma_trade), optional
        Replaces config.GAMMAS[name] (mechanisms, Section 12.16).
    use_cash_rule : bool
        False: the cash rule is not applied (Section 12.16). Default True.
    cash_bear : DataFrame, optional
        Bear forecasts of the assets the cash rule counts, if these differ
        from the portfolio assets (alternative cash rule, Section 12.16).
        By default the cash rule counts the portfolio's own assets.
    """
    n = returns.shape[1]
    uses_regimes = "JM-XGB" in name
    risk_version = name.endswith("risk)")          # Section 12.4: no cash rule, regimes in Sigma
    with_mandate = mandate is not None
    if uses_regimes:
        bear_arr = bear.loc[days, returns.columns].to_numpy(dtype=bool)
    row = {day: i for i, day in enumerate(days)}       # day -> row in bear_arr
    excluded = excluded or {}
    if cash_bear is not None:
        cash_bull_arr = ~cash_bear.loc[days].to_numpy(dtype=bool)

    def cash_signal(day, bull):
        """The bull forecasts the cash rule counts on `day`."""
        return cash_bull_arr[row[day]] if cash_bear is not None else bull

    def available(day):
        """True for the assets that may be held on `day`."""
        return np.array([day >= excluded.get(a, day) for a in returns.columns])

    # --- EW portfolios ---------------------------------------------------------
    if name.startswith("EW"):
        projection = MandateProjection(n, classes.loc[returns.columns], mandate) if with_mandate else None

        def target(day, t, w_pre):
            av = available(day)
            if uses_regimes:
                bull = ~bear_arr[row[day]] & av
                w = bull / bull.sum() if bull.any() else np.zeros(n)
                w = cash_rule(w, cash_signal(day, bull), active=use_cash_rule, min_bull=min_bull)
            else:
                w = av / av.sum()
            return projection.solve(w, av) if with_mandate else w

        return backtest(target, returns, excess, rf, days, cost=cost, rebalance=rebalance)

    # --- MinVar and MV portfolios ---------------------------------------------
    gamma_risk, gamma_trade = gammas if gammas is not None else config.GAMMAS[name]
    opt = MeanVariance(n, gamma_risk, gamma_trade,
                       classes=classes.loc[returns.columns] if with_mandate else None,
                       mandate=mandate, cost=cost)
    sigmas = ewm_covariances(excess)
    if name in ("MV", "MV (JM-XGB risk)"):
        # EWM mean of excess returns up to day t (row t), used for day t+1.
        ewm_mean = excess.ewm(halflife=config.MV_MEAN_HALFLIFE).mean().to_numpy()
    if name == "MV (JM-XGB)":
        mu_bull, mu_bear = mu_regime
        refits = mu_bull.index
    if risk_version:
        vol_bull, vol_bear = vol_regime
        refits = vol_bull.index

    def target(day, t, w_pre):
        sigma = sigmas[t - 1]                   # estimated with data up to day t-1
        av = available(day)
        if risk_version:
            bull = ~bear_arr[row[day]]
            refit = refits[refits <= day][-1]
            vol = np.where(bull, vol_bull.loc[refit, returns.columns], vol_bear.loc[refit, returns.columns])
            sigma = regime_covariance(sigma, vol)
            mu = np.full(n, config.MU_BULL) if name.startswith("MinVar") else ewm_mean[t - 1]
        elif name == "MinVar":
            mu = np.full(n, config.MU_BULL)
        elif name == "MV":
            mu = ewm_mean[t - 1]
        else:
            bull = ~bear_arr[row[day]]
            if name == "MinVar (JM-XGB)":
                mu = np.where(bull, config.MU_BULL, 0.0)
            else:
                refit = refits[refits <= day][-1]      # the model in use on this day
                mu = np.where(bull, mu_bull.loc[refit, returns.columns],
                              mu_bear.loc[refit, returns.columns])
        w = opt.solve(mu, sigma, w_pre, av)
        if uses_regimes and not risk_version:
            # The cash rule is dropped within the mandate (Section 12.1).
            w = cash_rule(w, cash_signal(day, ~bear_arr[row[day]] & av),
                          active=use_cash_rule and not with_mandate, min_bull=min_bull)
        return w

    return backtest(target, returns, excess, rf, days, cost=cost, rebalance=rebalance)


def run_grouped_ew(returns, excess, rf, days, bear, is_sector,
                   min_bull=config.MIN_BULL_ASSETS_AGGREGATE, cost=config.COST):
    """
    Grouped EW (JM-XGB) on the sector universe (design_choices.md, Section 12.15;
    the same rule as 5_Extensions/17_grouped_ew.ipynb, as Shu et al., no mandate).

    The 10 sectors form one investment group, and each other asset is its own
    group (12 groups). The sector group is bull if at least one sector is
    forecast bull. Each bull group gets 1 / (number of bull groups); the sector
    group's share is split equally over the sectors forecast bull. Cash rule:
    100 % risk-free if fewer than `min_bull` groups are bull (3 or fewer of 12).

    is_sector : boolean array over returns.columns, True for the sectors.
    """
    n = returns.shape[1]
    is_sector = np.asarray(is_sector, dtype=bool)
    bear_arr = bear.loc[days, returns.columns].to_numpy(dtype=bool)
    row = {day: i for i, day in enumerate(days)}

    def target(day, t, w_pre):
        bull = ~bear_arr[row[day]]
        sector_bull = bull & is_sector
        other_bull = bull & ~is_sector
        groups_bull = other_bull.sum() + sector_bull.any()
        w = np.zeros(n)
        if groups_bull < min_bull:
            return w
        w[other_bull] = 1 / groups_bull
        if sector_bull.any():
            w[sector_bull] = 1 / groups_bull / sector_bull.sum()
        return w

    return backtest(target, returns, excess, rf, days, cost=cost)


def run_fixed_mix(weights, returns, excess, rf, days, cost=config.COST, rebalance=None):
    """Backtest a fixed-mix benchmark (dict asset -> weight), rebalanced daily."""
    cols = list(weights)
    w = np.array([weights[a] for a in cols])
    return backtest(lambda day, t, w_pre: w, returns[cols], excess[cols], rf, days,
                    cost=cost, rebalance=rebalance)


# =============================================================================
# 6. Performance measures (Shu et al., Table 6)
# =============================================================================
def max_drawdown(total):
    """Largest fall of the total-return wealth curve from a previous peak."""
    wealth = (1 + total).cumprod()
    return (wealth / wealth.cummax() - 1).min()


def performance(result):
    """The measures of design_choices.md, Section 9.4, for one backtest."""
    ex = result["excess"]
    ret = ex.mean() * config.TRADING_DAYS
    vol = ex.std() * np.sqrt(config.TRADING_DAYS)
    mdd = max_drawdown(result["total"])
    return pd.Series({
        "Return": ret,
        "Volatility": vol,
        "Sharpe": ret / vol,
        "MDD": mdd,
        "Calmar": ret / abs(mdd),
        # One-way turnover (half of buys + sells), as Shu et al. report it.
        "Turnover": 0.5 * result["turnover"].mean() * config.TRADING_DAYS,
        "Leverage": result["weights"].sum(axis=1).mean(),
    })


# =============================================================================
# 7. Asset classes (only used within the mandate)
# =============================================================================
def asset_classes(assets, category):
    """
    Asset class of each asset (design_choices.md, Section 12.1):
    Equities = the sectors, the S&P 500 (only in Shu et al.'s universe, Section
    12.2) and config.OTHER_EQUITIES, Bonds = config.BONDS, Alternatives =
    config.ALTERNATIVES.
    """
    classes = {}
    for a in assets:
        if category[a] == "Sector" or a == config.BENCHMARK or a in config.OTHER_EQUITIES:
            classes[a] = "Equities"
        elif a in config.BONDS:
            classes[a] = "Bonds"
        elif a in config.ALTERNATIVES:
            classes[a] = "Alternatives"
        else:
            raise ValueError(f"No asset class for {a}")
    return pd.Series(classes, name="asset_class")


# =============================================================================
# 8. The mandate as constraints in the optimisation
# =============================================================================
def mandate_constraints(w, classes, mandate):
    """
    The asset-class ranges and the cash range (design_choices.md, Section 12.1)
    as cvxpy constraints. `classes` is the asset class of each position in w.

    With mandate["relative"] = True (Section 12.3), the asset-class ranges apply
    to the invested part of the portfolio instead of the whole portfolio:
    lo * sum(w) <= sum of the class <= hi * sum(w). This keeps the ranges
    feasible when the cash limit is high.
    """
    relative = mandate.get("relative", False)
    constraints = []
    for name, bounds in mandate.items():
        if name == "relative":
            continue
        lo, hi = bounds
        if name == "Cash":
            # Cash = 1 - sum(w), so lo <= cash <= hi  <=>  1 - hi <= sum(w) <= 1 - lo.
            constraints += [cp.sum(w) >= 1 - hi, cp.sum(w) <= 1 - lo]
        else:
            members = np.flatnonzero(np.asarray(classes) == name)
            total = cp.sum(w) if relative else 1
            constraints += [cp.sum(w[members]) >= lo * total, cp.sum(w[members]) <= hi * total]
    return constraints


# =============================================================================
# 9. Projection onto the mandate (EW portfolios within the mandate)
# =============================================================================
class MandateProjection:
    """
    The weights within the mandate that are closest to a target in squared
    distance: minimise ||w - target||^2 subject to the mandate, the 40 % limit
    per asset and sum(w) <= 1.
    """

    def __init__(self, n, classes, mandate, max_weight=config.MAX_WEIGHT):
        self.w = cp.Variable(n)
        self.target = cp.Parameter(n)
        self.ub = cp.Parameter(n)
        self.max_weight = max_weight
        constraints = [self.w >= 0, self.w <= self.ub, cp.sum(self.w) <= 1]
        constraints += mandate_constraints(self.w, classes, mandate)
        self.problem = cp.Problem(cp.Minimize(cp.sum_squares(self.w - self.target)), constraints)

    def solve(self, target, available=None):
        self.target.value = target
        self.ub.value = self.max_weight * (np.ones(len(target)) if available is None else available)
        self.problem.solve(solver=cp.CLARABEL)
        return np.clip(self.w.value, 0, None)


# =============================================================================
# 10. Regime-dependent volatilities (design_choices.md, Section 12.4)
# =============================================================================
def regime_vol(jm_labels, excess, chosen):
    """
    For every asset and refit date: the standard deviation of daily excess
    returns on the days of the training window that the jump model (with the
    chosen penalty) labelled bull, and the same for bear (design_choices.md,
    Section 12.4). Same layout as regime_mu.
    """
    bull, bear = {}, {}
    for a in chosen.columns:
        b, s = {}, {}
        for refit, lam in chosen[a].items():
            labels = jm_labels[a][(refit, lam)].dropna()
            r = excess[a].loc[labels.index]
            b[refit] = r[labels == 0].std()
            s[refit] = r[labels == 1].std()
        bull[a], bear[a] = pd.Series(b), pd.Series(s)
    bull, bear = pd.DataFrame(bull), pd.DataFrame(bear)
    # A regime that never occurred in the window: use the other regime's volatility.
    return bull.fillna(bear), bear.fillna(bull)


def regime_covariance(sigma, vol):
    """
    Section 12.4: the correlations of `sigma` combined with the volatilities
    `vol`, i.e. D C D with C = corr(sigma) and D = diag(vol).
    """
    sd = np.sqrt(np.diag(sigma))
    corr = sigma / np.outer(sd, sd)
    return corr * np.outer(vol, vol)


# =============================================================================
# 11. Rebalancing days (robustness, design_choices.md, Section 11)
# =============================================================================
def rebalance_days(days, freq):
    """The first trading day of each week ("W") or month ("M") among `days`."""
    if freq == "W":
        iso = days.isocalendar()
        keys = [iso.year.to_numpy(), iso.week.to_numpy()]
    else:
        keys = [days.year, days.month]
    first = days.to_series().groupby(keys).transform("min") == days
    return set(days[first.to_numpy()])


# =============================================================================
# 12. Black-Litterman around the strategic benchmark (design_choices.md, 12.11)
# =============================================================================
def reference_weights(assets, category, strategic=config.BENCHMARK_STRATEGIC):
    """
    The strategic benchmark on the portfolio assets: its S&P 500 weight is split
    equally over the sectors, all other weights are kept, and assets that are not
    in the benchmark get 0.
    """
    sectors = [a for a in assets if category[a] == "Sector"]
    w = pd.Series(0.0, index=assets)
    for a, weight in strategic.items():
        if a == config.BENCHMARK:
            w[sectors] += weight / len(sectors)
        else:
            w[a] += weight
    assert np.isclose(w.sum(), 1.0), w.sum()
    return w


def black_litterman_mu(sigma, w_ref, q, gamma_risk):
    """
    Black-Litterman posterior mean with one absolute view per asset (P = I) and
    Omega = tau * diag(Sigma) (He & Litterman, 1999), so tau cancels out:

        pi = 2 gamma_risk Sigma w_ref            (equilibrium returns)
        mu = (Sigma^-1 + D^-1)^-1 (Sigma^-1 pi + D^-1 q),   D = diag(Sigma)

    Sigma^-1 pi is simply 2 gamma_risk w_ref, so Sigma is never inverted.
    With q = None (no views), mu = pi.
    """
    pi = 2 * gamma_risk * sigma @ w_ref
    if q is None:
        return pi
    d_inv = 1 / np.diag(sigma)
    # (Sigma^-1 + D^-1)^-1 x = Sigma (I + D^-1 Sigma)^-1 x
    rhs = 2 * gamma_risk * w_ref + d_inv * q
    return sigma @ np.linalg.solve(np.eye(len(q)) + d_inv[:, None] * sigma, rhs)


def run_black_litterman(name, returns, excess, rf, days, w_ref, bear=None, mu_regime=None,
                        classes=None, mandate=None, cost=config.COST):
    """
    Backtest BL (baseline) or BL (JM-XGB). Both use the optimisation of Section
    9.1 with the gammas of config.GAMMAS; BL (JM-XGB) adds the regime return
    forecasts of MV (JM-XGB) as views. No cash rule.
    """
    n = returns.shape[1]
    gamma_risk, gamma_trade = config.GAMMAS[name]
    opt = MeanVariance(n, gamma_risk, gamma_trade,
                       classes=classes.loc[returns.columns] if mandate is not None else None,
                       mandate=mandate, cost=cost)
    sigmas = ewm_covariances(excess)
    w_ref = w_ref[returns.columns].to_numpy()
    uses_views = name == "BL (JM-XGB)"
    if uses_views:
        bear_arr = bear.loc[days, returns.columns].to_numpy(dtype=bool)
        row = {day: i for i, day in enumerate(days)}
        mu_bull, mu_bear = mu_regime
        refits = mu_bull.index

    def target(day, t, w_pre):
        sigma = sigmas[t - 1]                   # estimated with data up to day t-1
        q = None
        if uses_views:
            refit = refits[refits <= day][-1]   # the model in use on this day
            q = np.where(bear_arr[row[day]], mu_bear.loc[refit, returns.columns],
                         mu_bull.loc[refit, returns.columns])
        return opt.solve(black_litterman_mu(sigma, w_ref, q, gamma_risk), sigma, w_pre)

    return backtest(target, returns, excess, rf, days, cost=cost)


# =============================================================================
# 13. Risk parity with regime forecasts (design_choices.md, 12.12)
# =============================================================================
def risk_parity_weights(sigma, held=None, tol=config.RP_TOL, max_iter=config.RP_MAX_ITER):
    """
    Equal risk contribution weights over the `held` assets (all if None):
    w_i (Sigma w)_i is the same for every held asset, w >= 0 and sum(w) = 1.

    Cyclical coordinate descent (Griveau-Billion et al., 2013): with risk budget
    b = 1/m for the m held assets, each y_i solves
        Sigma_ii y_i^2 + c_i y_i - b = 0,   c_i = sum_{j != i} Sigma_ij y_j,
    i.e. y_i = (-c_i + sqrt(c_i^2 + 4 Sigma_ii b)) / (2 Sigma_ii). Then w = y / sum(y).
    """
    n = sigma.shape[0]
    held = np.ones(n, dtype=bool) if held is None else np.asarray(held, dtype=bool)
    idx = np.flatnonzero(held)
    w = np.zeros(n)
    if len(idx) == 0:
        return w
    s = sigma[np.ix_(idx, idx)]
    b = 1.0 / len(idx)
    y = 1 / np.sqrt(np.diag(s))                 # start: inverse volatility
    y /= y.sum()
    for _ in range(max_iter):
        largest_change = 0.0
        for i in range(len(idx)):
            c = s[i] @ y - s[i, i] * y[i]
            new = (-c + np.sqrt(c * c + 4 * s[i, i] * b)) / (2 * s[i, i])
            largest_change = max(largest_change, abs(new - y[i]))
            y[i] = new
        if largest_change < tol:
            break
    else:
        raise RuntimeError("Risk parity did not converge")
    w[idx] = y / y.sum()
    return w


def run_risk_parity(name, returns, excess, rf, days, bear=None, classes=None, mandate=None,
                    min_bull=config.MIN_BULL_ASSETS, cost=config.COST):
    """
    Backtest RP (baseline): equal risk contribution over all assets, or
    RP (JM-XGB): equal risk contribution over the assets forecast bull, with the
    cash rule. Within the mandate, the weights are projected onto the ranges
    after the cash rule (as EW, Section 12.1). Rebalanced daily.
    """
    n = returns.shape[1]
    sigmas = ewm_covariances(excess)
    uses_regimes = name == "RP (JM-XGB)"
    if uses_regimes:
        bear_arr = bear.loc[days, returns.columns].to_numpy(dtype=bool)
        row = {day: i for i, day in enumerate(days)}
    projection = (MandateProjection(n, classes.loc[returns.columns], mandate)
                  if mandate is not None else None)

    def target(day, t, w_pre):
        sigma = sigmas[t - 1]
        if uses_regimes:
            bull = ~bear_arr[row[day]]
            w = cash_rule(risk_parity_weights(sigma, bull), bull, active=True, min_bull=min_bull)
        else:
            w = risk_parity_weights(sigma)
        return projection.solve(w) if projection is not None else w

    return backtest(target, returns, excess, rf, days, cost=cost)
