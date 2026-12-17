"""
evaluation.py
=============
Statistical evaluation of the results (design_choices.md, Section 10).

Used by the scripts in 4_Evaluation/ and by several notebooks:

1. sharpe_difference_test  is the Sharpe ratio of one strategy higher than another's?
                           (studentized circular block bootstrap, Ledoit & Wolf, 2008,
                           block length by their Algorithm 3.1; the previous method,
                           sharpe_difference_test_stationary, is kept for comparison)
2. regime_separation       do bull and bear forecasts separate the returns?
                           (difference in means with Newey-West standard errors)
3. forecast_correlation    correlation between return forecasts and realised returns
                           (Shu et al., Table 7)
4. regime_stats            OOS statistics of the forecast regimes, for one model
   regime_stats_latex      the same as a LaTeX table body (HMM and JM-XGB tables)
"""

import numpy as np
import pandas as pd

from src import config


# =============================================================================
# 1. Sharpe ratio difference: bootstrap tests
# =============================================================================
def stationary_bootstrap_indices(n, block_length, rng):
    """
    Row numbers of one stationary bootstrap sample (Politis & Romano, 1994).

    The sample is built from blocks of consecutive days that start at a random
    day. Each block ends with probability 1/block_length after every day, so
    the blocks have random lengths with mean `block_length`. Keeping days
    together in blocks preserves the short-term dependence of daily returns
    (volatility clustering), which an ordinary bootstrap would destroy.
    """
    # Which positions start a new block (the first always does).
    new_block = rng.random(n) < 1 / block_length
    new_block[0] = True
    block = np.cumsum(new_block) - 1                 # block number of each position
    first = np.flatnonzero(new_block)                # position where each block starts
    start_day = rng.integers(n, size=len(first))     # random first day of each block
    # Within a block, take consecutive days (wrapping around at the end of the sample).
    offset = np.arange(n) - first[block]
    return (start_day[block] + offset) % n


def annual_sharpe(x):
    return x.mean(axis=0) / x.std(axis=0, ddof=1) * np.sqrt(config.TRADING_DAYS)


def _paired_array(a, b):
    """The two series as a (T, 2) array, after checking that they have identical days."""
    if not a.index.equals(b.index):
        raise ValueError("The two return series must have identical dates, in the same order.")
    if a.isna().any() or b.isna().any():
        raise ValueError("The two return series must not contain missing values.")
    return np.column_stack([a.to_numpy(dtype=float), b.to_numpy(dtype=float)])


def sharpe_difference_test_stationary(a, b, block_length=21, n_boot=10_000,
                                      seed=config.RANDOM_STATE):
    """
    Stationary bootstrap (design_choices.md, Section 10.2). Not studentized.

    Test H0: Sharpe(a) = Sharpe(b) with the stationary bootstrap (Politis &
    Romano, 1994; mean block length 21 days), both series resampled on the same
    days. p-value: share of the bootstrap differences, centred on the observed
    difference, at least as far from 0 as the observed difference (two-sided,
    'basic' bootstrap). Confidence interval: percentiles of the bootstrap
    differences.
    """
    x = _paired_array(a, b)
    observed = annual_sharpe(x)
    diff = observed[0] - observed[1]

    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        s = annual_sharpe(x[stationary_bootstrap_indices(len(x), block_length, rng)])
        boot[i] = s[0] - s[1]

    centred = boot - diff
    return {
        "Sharpe": observed[0],
        "Sharpe (baseline)": observed[1],
        "Difference": diff,
        "CI low": np.quantile(boot, 0.025),
        "CI high": np.quantile(boot, 0.975),
        "p-value": np.mean(np.abs(centred) >= abs(diff)),
    }


# -----------------------------------------------------------------------------
# Ledoit & Wolf (2008): studentized circular block bootstrap
# -----------------------------------------------------------------------------
# Notation as in Ledoit & Wolf (2008), Section 3. For the two daily excess
# return series i and n, v = (mu_i, mu_n, gamma_i, gamma_n) holds the means and
# the uncentred second moments, and the Sharpe ratio difference is
#     Delta = f(v) = mu_i / sqrt(gamma_i - mu_i^2) - mu_n / sqrt(gamma_n - mu_n^2)   (eq. 2).
# All computations are on the daily scale; Delta and its standard error are
# multiplied by sqrt(252) at the end, which leaves the studentized statistics,
# the p-value and the coverage unchanged.

def _moments(x):
    """v = (mu_i, mu_n, gamma_i, gamma_n) along the time axis (-2) of x[..., T, 2]."""
    return np.concatenate([x.mean(axis=-2), (x ** 2).mean(axis=-2)], axis=-1)


def _sharpe_diff(v):
    """f(v) of eq. (2)."""
    return (v[..., 0] / np.sqrt(v[..., 2] - v[..., 0] ** 2)
            - v[..., 1] / np.sqrt(v[..., 3] - v[..., 1] ** 2))


def _gradient(v):
    """Gradient of f(v), below eq. (4)."""
    a, b, c, d = (v[..., k] for k in range(4))
    return np.stack([c / (c - a ** 2) ** 1.5,
                     -d / (d - b ** 2) ** 1.5,
                     -0.5 * a / (c - a ** 2) ** 1.5,
                     0.5 * b / (d - b ** 2) ** 1.5], axis=-1)


def _qs_kernel(z):
    """Quadratic-Spectral kernel (Andrews, 1991, eq. 2.7)."""
    z = np.asarray(z, dtype=float)
    out = np.ones_like(z)
    nz = z != 0
    u = 6 * np.pi * z[nz] / 5
    out[nz] = 25 / (12 * np.pi ** 2 * z[nz] ** 2) * (np.sin(u) / u - np.cos(u))
    return out


def hac_covariance(y):
    """
    Long-run covariance Psi of the (T, k) series y (already centred), estimated
    with the prewhitened Quadratic-Spectral kernel of Andrews & Monahan (1992)
    and the automatic bandwidth of Andrews (1991). This is the estimator that
    Ledoit & Wolf (2008, Section 3.2.2) propose for s(Delta-hat).

    Steps: (1) prewhiten with a VAR(1), e_t = y_t - A y_{t-1}; singular values of
    A above 0.97 are capped at 0.97 (Andrews & Monahan, 1992), so that (I - A)
    can be inverted; (2) bandwidth S_T = 1.3221 (alpha(2) T)^(1/5), with alpha(2)
    from univariate AR(1) fits to the columns of e, equal weights; (3) QS kernel
    estimate of the long-run covariance of e, all lags, computed by FFT;
    (4) recolour, Psi = (I - A)^-1 Psi_e (I - A)^-T, and apply the T / (T - 4)
    small-sample adjustment of Ledoit & Wolf (2008, Section 3.1).
    """
    T, k = y.shape
    # (1) VAR(1) prewhitening
    Y0, Y1 = y[:-1], y[1:]
    A = np.linalg.lstsq(Y0, Y1, rcond=None)[0].T          # y_t = A y_{t-1} + e_t
    U, s, Vt = np.linalg.svd(A)
    A = U @ np.diag(np.minimum(s, 0.97)) @ Vt
    e = Y1 - Y0 @ A.T
    n = len(e)

    # (2) Automatic bandwidth (Andrews, 1991, eq. 6.4 with AR(1) approximations)
    rho = np.sum(e[1:] * e[:-1], axis=0) / np.sum(e[:-1] ** 2, axis=0)
    sig2 = np.mean((e[1:] - rho * e[:-1]) ** 2, axis=0)
    num = np.sum(4 * rho ** 2 * sig2 ** 2 / (1 - rho) ** 8)
    den = np.sum(sig2 ** 2 / (1 - rho) ** 4)
    bandwidth = 1.3221 * (num / den * n) ** 0.2

    # (3) QS kernel estimate with all lags. Gamma(j) = (1/n) sum_t e_{t+j} e_t'.
    m = 1 << int(np.ceil(np.log2(2 * n)))
    F = np.fft.rfft(e, n=m, axis=0)
    cross = np.fft.irfft(F[:, :, None] * np.conj(F[:, None, :]), n=m, axis=0) / n
    lags = np.arange(m)
    lags = np.where(lags < m // 2, lags, lags - m)          # negative lags at the end
    keep = np.abs(lags) <= n - 1
    w = _qs_kernel(lags[keep] / bandwidth)
    psi_e = np.tensordot(w, cross[keep], axes=(0, 0))
    psi_e = (psi_e + psi_e.T) / 2

    # (4) Recolour and adjust
    D = np.linalg.inv(np.eye(k) - A)
    return T / (T - 4) * D @ psi_e @ D.T


def _standard_error(x):
    """s(Delta-hat) of eq. (5) for the (T, 2) daily returns x, with the HAC Psi."""
    v = _moments(x)
    y = np.column_stack([x - v[:2], x ** 2 - v[2:]])
    g = _gradient(v)
    return np.sqrt(g @ hac_covariance(y) @ g / len(x))


def circular_block_indices(T, block_length, n_samples, rng):
    """
    Row numbers of n_samples circular block bootstrap samples (Politis &
    Romano, 1992), shape (n_samples, T). Each sample joins ceil(T / b) blocks of
    b consecutive days that start at a random day and wrap around the end of
    the sample, and is cut to length T.
    """
    b = int(block_length)
    n_blocks = -(-T // b)
    starts = rng.integers(T, size=(n_samples, n_blocks))
    idx = (starts[:, :, None] + np.arange(b)) % T
    return idx.reshape(n_samples, n_blocks * b)[:, :T]


def _bootstrap_statistics(x, delta, block_length, n_boot, rng, batch=2_000):
    """
    The centred studentized statistics |Delta* - Delta-hat| / s(Delta*) of
    eq. (6) for n_boot circular block bootstrap samples of x.

    s(Delta*) is the 'natural' block standard error of Ledoit & Wolf (2008,
    Section 3.2.2, p. 854; Goetze & Kuensch, 1996): with l = floor(T / b) and
    zeta_j = b^(-1/2) * (sum of y*_t over the j-th bootstrap block),
    Psi* = (1/l) sum_j zeta_j zeta_j'.

    Each bootstrap sample consists of whole blocks (circular_block_indices), so
    all that is needed are the sums of z_t = (r_i, r_n, r_i^2, r_n^2) over the
    blocks: the moments v* are the sum of the block sums (the last block cut to
    T - l b days) divided by T, and zeta_j = (block sum_j - b v*) / sqrt(b). This
    gives exactly the same result as resampling the days one by one, with the
    same random numbers, but is much faster.
    """
    T = len(x)
    b = int(block_length)
    l = T // b
    n_blocks = -(-T // b)
    rest = T - l * b
    z = np.column_stack([x, x ** 2])
    cs = np.vstack([np.zeros((1, 4)), np.cumsum(np.vstack([z, z]), axis=0)])   # circular
    starts_all = np.arange(T)
    block_sum = cs[starts_all + b] - cs[starts_all]                              # (T, 4)
    part_sum = cs[starts_all + rest] - cs[starts_all] if rest else None

    out = np.empty(n_boot)
    for start in range(0, n_boot, batch):
        size = min(batch, n_boot - start)
        starts = rng.integers(T, size=(size, n_blocks))       # as in circular_block_indices
        full = block_sum[starts[:, :l]]                       # (size, l, 4)
        total = full.sum(axis=1)
        if rest:
            total += part_sum[starts[:, l]]
        v = total / T
        zeta = (full - b * v[:, None, :]) / np.sqrt(b)
        psi = np.matmul(zeta.transpose(0, 2, 1), zeta) / l
        g = _gradient(v)
        se = np.sqrt(np.einsum("nk,nkm,nm->n", g, psi, g) / T)
        out[start:start + size] = np.abs(_sharpe_diff(v) - delta) / se
    return out


def _bootstrap_statistics_by_day(x, delta, block_length, n_boot, rng, batch=500):
    """Slow reference version of _bootstrap_statistics that resamples the days (for tests)."""
    T = len(x)
    b = int(block_length)
    l = T // b
    out = np.empty(n_boot)
    for start in range(0, n_boot, batch):
        size = min(batch, n_boot - start)
        xs = x[circular_block_indices(T, b, size, rng)]
        v = _moments(xs)
        y = np.concatenate([xs - v[:, None, :2], xs ** 2 - v[:, None, 2:]], axis=-1)
        zeta = y[:, :l * b].reshape(size, l, b, 4).sum(axis=2) / np.sqrt(b)
        psi = np.einsum("nlk,nlm->nkm", zeta, zeta) / l
        g = _gradient(v)
        se = np.sqrt(np.einsum("nk,nkm,nm->n", g, psi, g) / T)
        out[start:start + size] = np.abs(_sharpe_diff(v) - delta) / se
    return out


def _critical_value(stats_boot, alpha):
    """
    z* of eq. (7): the k-th largest bootstrap statistic, k = floor(alpha (M + 1)).

    With this order statistic, the interval Delta-hat +/- z* s(Delta-hat)
    excludes 0 exactly when the p-value of eq. (9) is at most alpha, so the
    test and the interval always agree. (For M = 4999, as in Ledoit & Wolf's
    application, it is the usual (1 - alpha) quantile.)
    """
    k = int(np.floor(alpha * (len(stats_boot) + 1)))
    if k < 1:
        return np.inf
    return np.sort(stats_boot)[-k]


def sharpe_difference_test(a, b, block_length=None, n_boot=config.BOOTSTRAP_SAMPLES,
                           seed=config.RANDOM_STATE, alpha=0.05, calibration=None):
    """
    Test H0: Sharpe(a) = Sharpe(b) for two daily excess return series on the
    same days, with the studentized circular block bootstrap of Ledoit & Wolf
    (2008, Section 3.2.2 and Remark 3.2). design_choices.md, Section 10.

    1. From the original data: Delta-hat = Sharpe(a) - Sharpe(b) and its HAC
       standard error s(Delta-hat) (prewhitened QS kernel, eq. 5).
    2. Resample PAIRS of days with the circular block bootstrap (fixed block
       length b), so the correlation and the time series dependence are kept.
       For each sample, Delta* and the block standard error s(Delta*).
    3. p-value (eq. 9): PV = (#{|Delta* - Delta-hat| / s(Delta*) >= d} + 1) / (M + 1),
       with d = |Delta-hat| / s(Delta-hat). Two-sided. The bootstrap samples are
       drawn from the observed data, not from data that satisfy H0: the test
       inverts the confidence interval (Section 3.2).
    4. Symmetric studentized (1 - alpha) interval (eq. 7): Delta-hat +/- z* s(Delta-hat),
       z* from _critical_value, so the interval excludes 0 exactly when PV <= alpha.

    block_length: None (default) chooses it with calibrate_block_length
    (Algorithm 3.1); an integer fixes it. calibration: optional keyword
    arguments for calibrate_block_length.

    The Sharpe ratios use the standard deviation without degrees-of-freedom
    correction, as in Ledoit & Wolf (2008); they can differ from
    portfolios.performance in the third decimal.

    Returns
    -------
    dict with the two annualised Sharpe ratios, their difference, its HAC
    standard error, the (1 - alpha) interval, the p-value, the block length
    and (if calibrated) the estimated coverage of each candidate block length.
    """
    x = _paired_array(a, b)
    coverage = None
    if block_length is None:
        block_length, coverage = calibrate_block_length(a, b, alpha=alpha, **(calibration or {}))
    scale = np.sqrt(config.TRADING_DAYS)

    v = _moments(x)
    delta = _sharpe_diff(v)
    se = _standard_error(x)

    rng = np.random.default_rng(seed)
    stats_boot = _bootstrap_statistics(x, delta, block_length, n_boot, rng)
    d = abs(delta) / se
    z = _critical_value(stats_boot, alpha)
    sharpe = v[:2] / np.sqrt(v[2:] - v[:2] ** 2) * scale
    out = {
        "Sharpe": sharpe[0],
        "Sharpe (baseline)": sharpe[1],
        "Difference": delta * scale,
        "SE": se * scale,
        "CI low": (delta - z * se) * scale,
        "CI high": (delta + z * se) * scale,
        "p-value": (np.sum(stats_boot >= d) + 1) / (n_boot + 1),
        "Block length": int(block_length),
    }
    if coverage is not None:
        out["Coverage"] = coverage
    return out


def calibrate_block_length(a, b, block_sizes=config.BOOTSTRAP_BLOCK_GRID,
                           n_pseudo=config.CALIBRATION_SAMPLES,
                           n_boot=config.CALIBRATION_BOOT_SAMPLES,
                           residual_block=config.CALIBRATION_RESIDUAL_BLOCK,
                           seed=config.RANDOM_STATE, alpha=0.05, burn_in=100):
    """
    Choose the block length of sharpe_difference_test by calibration
    (Ledoit & Wolf, 2008, Algorithm 3.1, p. 854-855):

    1. Fit a semi-parametric model P-hat to the observed pairs: a VAR(1) with
       intercept, whose residuals are resampled with the stationary bootstrap
       (Politis & Romano, 1994; mean block length `residual_block`), as in
       Ledoit & Wolf's simulation study and applications (p. 856, 858).
    2. Generate n_pseudo pseudo series of length T from P-hat.
    3. For each pseudo series and each block length b, compute the (1 - alpha)
       studentized bootstrap interval with n_boot bootstrap samples.
    4. g(b) = share of the intervals that contain Delta-hat of the observed data.
    5. Choose the b with g(b) closest to 1 - alpha.

    Returns
    -------
    (chosen block length, pd.Series of the estimated coverage g(b))
    """
    x = _paired_array(a, b)
    T = len(x)
    delta_hat = _sharpe_diff(_moments(x))

    # 1. VAR(1) with intercept: x_t = c + A x_{t-1} + u_t
    X = np.column_stack([np.ones(T - 1), x[:-1]])
    coef = np.linalg.lstsq(X, x[1:], rcond=None)[0]           # (3, 2)
    c, A = coef[0], coef[1:].T
    u = x[1:] - X @ coef
    u = u - u.mean(axis=0)
    n_u = len(u)

    rng = np.random.default_rng(seed)

    # 2. All pseudo series at once: stationary bootstrap of the residuals and
    #    the VAR recursion, started at the sample mean, with a burn-in.
    length = T + burn_in
    eps = np.stack([u[np.resize(stationary_bootstrap_indices(n_u, residual_block, rng), length)]
                    for _ in range(n_pseudo)], axis=1)          # (length, n_pseudo, 2)
    xs = np.empty_like(eps)
    xs[0] = x.mean(axis=0)
    for t in range(1, length):
        xs[t] = c + xs[t - 1] @ A.T + eps[t]
    xs = np.transpose(xs[burn_in:], (1, 0, 2))                  # (n_pseudo, T, 2)

    # 3. Interval for each pseudo series and block length (s(Delta-hat) does not depend on b).
    hits = {bl: 0 for bl in block_sizes}
    for k in range(n_pseudo):
        v = _moments(xs[k])
        delta = _sharpe_diff(v)
        se = _standard_error(xs[k])
        for bl in block_sizes:
            z = _critical_value(_bootstrap_statistics(xs[k], delta, bl, n_boot, rng), alpha)
            hits[bl] += abs(delta - delta_hat) <= z * se

    # 4.-5.
    coverage = pd.Series({bl: hits[bl] / n_pseudo for bl in block_sizes}, name="Coverage")
    coverage.index.name = "Block length"
    chosen = int((coverage - (1 - alpha)).abs().idxmin())
    return chosen, coverage


# =============================================================================
# 2. Regime separation: Newey-West
# =============================================================================
def newey_west_lags(n):
    """Rule-of-thumb lag length of Newey & West (1994): floor(4 (n/100)^(2/9))."""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def regime_separation(exret, bear, lags=None):
    """
    Average excess return on days forecast bull minus days forecast bear, with
    a Newey-West (HAC) standard error.

    This is the OLS regression exret_t = a + b * bull_t + e_t, where bull_t is 1
    on days forecast bull. b is the difference in means. The Newey-West
    standard error accounts for autocorrelation and changing volatility in the
    daily returns (the forecasts are persistent, so the regressor is too).

    Returns
    -------
    dict with the annualised mean on bull and bear days, the annualised
    difference, its t-statistic and two-sided p-value (normal approximation),
    and the annualised HAC standard error, the 95 % confidence
    interval (difference +- 1.96 SE), the lag and the number of bull and bear days.
    `lags` = None uses the rule of newey_west_lags (Section 10).
    """
    from scipy import stats

    y = exret.loc[bear.index].to_numpy()
    bull = (~bear.astype(bool)).to_numpy().astype(float)
    X = np.column_stack([np.ones_like(bull), bull])
    n = len(y)

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ beta
    XtX_inv = np.linalg.inv(X.T @ X)

    # Newey-West estimate of the long-run covariance of X'u (Bartlett weights).
    L = newey_west_lags(n) if lags is None else int(lags)
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for lag in range(1, L + 1):
        w = 1 - lag / (L + 1)
        G = Xu[lag:].T @ Xu[:-lag]
        S += w * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv

    se = np.sqrt(cov[1, 1])
    t = beta[1] / se
    return {
        "Mean bull (ann.)": (beta[0] + beta[1]) * config.TRADING_DAYS,
        "Mean bear (ann.)": beta[0] * config.TRADING_DAYS,
        "Difference (ann.)": beta[1] * config.TRADING_DAYS,
        "t-stat": t,
        "p-value": 2 * (1 - stats.norm.cdf(abs(t))),
        "SE (ann.)": se * config.TRADING_DAYS,
        "CI low (ann.)": (beta[1] - 1.959964 * se) * config.TRADING_DAYS,
        "CI high (ann.)": (beta[1] + 1.959964 * se) * config.TRADING_DAYS,
        "Lags": L,
        "Bull days": int(bull.sum()),
        "Bear days": int(n - bull.sum()),
    }


def masked_mean_hac(z, mask, lags=None):
    """
    Mean of z over the days where mask is True, with a Newey-West standard error
    computed on the FULL trading calendar (Section 12.23).

    The mean m = sum(mask * z) / sum(mask) is the OLS estimate of z_t = m + e_t on
    the masked days. Its influence on day t is mask_t (z_t - m) / mean(mask); days
    outside the mask contribute 0 but keep their place in the calendar, so the lags
    of the Bartlett kernel are lags in trading days (no compression of the series).

    Returns (mean, standard error, lag).
    """
    z = np.asarray(z, dtype=float)
    m_ = np.asarray(mask, dtype=bool)
    n = len(z)
    mean = z[m_].mean()
    psi = np.where(m_, z - mean, 0.0) / m_.mean()
    L = newey_west_lags(n) if lags is None else int(lags)
    S = psi @ psi
    for lag in range(1, L + 1):
        S += 2 * (1 - lag / (L + 1)) * (psi[lag:] @ psi[:-lag])
    return mean, np.sqrt(S) / n, L


# =============================================================================
# 3. Correlation of return forecasts with realised returns (Shu et al., Table 7)
# =============================================================================
def forecast_correlation(forecasts, realised):
    """
    Correlation between daily return forecasts and realised returns, for each
    asset and pooled over all assets ("Overall").

    Both inputs are DataFrames with days as rows and assets as columns; the
    forecast on day d is the forecast FOR day d.
    """
    f, r = forecasts.align(realised, join="inner")
    per_asset = {a: f[a].corr(r[a]) for a in f.columns}
    pooled = pd.Series(f.to_numpy().ravel()).corr(pd.Series(r.to_numpy().ravel()))
    return pd.Series({"Overall": pooled, **per_asset})


# =============================================================================
# 4. OOS regime statistics (descriptive table for the thesis)
# =============================================================================
def regime_stats(ret, bear, *, excess=None):
    """
    Realised total returns on the days forecast bull and bear, one row per asset.

    Parameters
    ----------
    ret : DataFrame
        Daily total returns, test days as rows, assets as columns.
    bear : DataFrame of bool
        The forecasts on the same days (True = bear).
    excess : DataFrame, optional
        Daily excess returns on the same days, used for Sharpe ratios. If
        omitted, the ratios use total returns.

    Returns
    -------
    DataFrame with mu and sigma of the total returns (% annualised), annualised
    Sharpe ratios and persistence
    (average length of a regime spell in trading days) for bull and bear, and the
    number of switches over the period. No trading costs.
    """
    sharpe_returns = ret if excess is None else excess
    rows = {}
    for a in bear.columns:
        r, b = ret[a], bear[a].astype(bool)
        spells = b.groupby((b != b.shift()).cumsum()).agg(["first", "size"])
        row = {}
        for name, state in [("bull", False), ("bear", True)]:
            in_regime = b == state
            mu = r[in_regime].mean() * config.TRADING_DAYS
            sigma = r[in_regime].std() * np.sqrt(config.TRADING_DAYS)
            row[f"mu_{name}"] = 100 * mu
            row[f"sigma_{name}"] = 100 * sigma
            row[f"sharpe_{name}"] = annual_sharpe(sharpe_returns[a][in_regime])
            row[f"persistence_{name}"] = spells.loc[spells["first"] == state, "size"].mean()
        row["switches"] = int((b != b.shift()).iloc[1:].sum())
        rows[a] = row
    return pd.DataFrame(rows).T


def regime_stats_latex(stats, path, benchmark=config.BENCHMARK):
    """
    Write the table of regime_stats as a LaTeX table body (between toprule and
    bottomrule), with the benchmark (S&P 500) as the last row below a rule.
    """
    def number(v, digits):
        return f"{v:.{digits}f}".replace("-", "$-$")

    lines = [
        r" & \multicolumn{2}{c}{$\mu$ (\%, ann.)} & \multicolumn{2}{c}{$\sigma$ (\%, ann.)}"
        r" & \multicolumn{2}{c}{Sharpe} & \multicolumn{2}{c}{Persistence (days)} & \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"Asset & Bull & Bear & Bull & Bear & Bull & Bear & Bull & Bear & Switches \\",
        r"\midrule",
    ]
    for a, s in stats.iterrows():
        if a == benchmark:
            lines.append(r"\midrule")
            name = "LargeCap (S\\&P 500)"
        else:
            name = config.ABBREVIATIONS[a]
        cells = [number(s.mu_bull, 1), number(s.mu_bear, 1),
                 number(s.sigma_bull, 1), number(s.sigma_bear, 1),
                 number(s.sharpe_bull, 2), number(s.sharpe_bear, 2),
                 f"{s.persistence_bull:.0f}", f"{s.persistence_bear:.0f}", f"{s.switches:.0f}"]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return "\n".join(lines)
