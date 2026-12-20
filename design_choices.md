# Design choices

This document describes the final implementation behind the empirical results of the thesis. The
method extends Shu, Yu & Mulvey (2025), *Dynamic asset allocation with asset-specific regime
forecasts* (JM-XGB), from one US large-cap index to the ten S&P 500 sectors. Our own choices
are marked **(own choice)**. Each section names the code that implements it; all settings are
in `src/config.py`.

Section numbers are referred to in the code comments (e.g. "design_choices.md, Section 9.3").
Sections 12.x keep the numbers used in the code, so not every number appears; numbers that are
not listed below refer to exploratory analyses that are not part of the thesis (see Section 12).

---

## 1. Data

| Item | Choice |
|---|---|
| Source | Bloomberg (licensed, `data/raw/asset_data.csv`, not distributed); FRED for rates and the VIX (`data/README.md`) |
| Frequency | Daily closing levels |
| Currency | USD |
| Index type | Total return (gross), except as noted in Section 2 |
| Sample | 1990-01-02 to 2026-09-30 (`config.END_DATE`) |
| Trading calendar | US trading days of the official NYSE calendar (`exchange_calendars`, "XNYS"). Weekdays on which the NYSE was closed (334 days) are removed from all series before returns are computed, so a move of a non-US index on a US holiday enters the next US trading day's return. Check: the S&P 500 total return index is unchanged on exactly these days **(own choice)** |
| Returns | Simple daily returns from index levels; a missing level gives a missing return |
| Backfilling | Chained on returns: the backfill series before the stated date, the main index from its first valid daily return (Section 2) |
| Risk-free rate | US 3-month Treasury yield (FRED DGS3MO); daily rate on day t = yield of day t−1 / 100 / 252 **(own choice of conversion)**. FRED gaps are filled with the latest earlier value |
| Excess returns | Return minus the daily risk-free rate |

Code: `src/data.py`, `0_Data/00_data.ipynb`.

## 2. Asset universe

| Group | Asset | Index (Bloomberg) | Backfill before |
|---|---|---|---|
| Equities | 10 S&P 500 sectors | SPTRCOND, SPTRCONS, SPTRENRS, SPTRFINL, SPTRHLTH, SPTRINDU, SPTRINFT, SPTRMATR, SPTRTELS, SPTRUTIL | – |
| Equities | MidCap | SPTRMDCP | VEXMX, 1991-07-01 **(own choice)** |
| Equities | SmallCap | RU20INTR | – |
| Equities | EAFE | GDDUEAFE | Constructed from MXEA, 1999-01-01 **(own choice)** |
| Equities | EM | GDUEEGF | Constructed from MXEF, 1999-01-01 **(own choice)** |
| Bonds | AggBond | LBUSTRUU | – |
| Bonds | Treasury | LUTLTRUU | SPBDUSLT, 1994-03-02 |
| Bonds | HighYield | IBOXHY | VWEHX, 1999-01-04 |
| Bonds | Corporate | LUACTRUU | – |
| Alternatives | REIT | DJUSRET | FRESX, 1992-01-03 |
| Alternatives | Commodity | DBLCDBCT (total return) | – |
| Alternatives | Gold | XAU Curncy (spot) | – |
| Large cap | S&P 500 ("LargeCap") | SPTR | – |

- **Sector universe:** the 10 sectors and the 11 other assets (21 risky assets).
- **Aggregate universe:** the S&P 500 and the same 11 other assets (12 risky assets).
- The Real Estate sector (SPTRRLST) is excluded (`config.EXCLUDE_ASSETS`): it starts on
  2001-10-09, too late for the first training windows, and overlaps with REIT.

MidCap, EAFE and EM are backfilled because these indices have no daily data at the start of the
sample. Before 1999 the MSCI gross total return indices are observed about 69 days a year; the
constructed EAFE and EM series combine the daily MSCI price indices with a dividend factor spread
evenly over the trading days of each month, so that their monthly returns equal those of the
gross total return indices.

### 2.1 Known data limitations

- **HighYield before 1999 (VWEHX).** A mutual fund quoted with two decimals at about 7.5, so
  the smallest daily move is about 0.13 % and 43 % of the daily returns in 1990–1998 are 0. Over
  1999–2026 VWEHX has a correlation of 0.70 with IBOXHY and a lower volatility (4.7 % vs.
  5.9 %). The downside deviation features of HighYield are therefore too low in training windows
  that start before 1999.
- **REIT before 1992 (FRESX)** and **MidCap before 1991-07 (VEXMX)** are also mutual funds
  (12 % and 5 % zero returns); they enter only the first one or two training windows.
- **Gold in the 1990s.** Up to about 30 daily returns a year are exactly 0, probably due to
  rounded spot prices.
- **US bond market holidays.** On Columbus Day and Veterans Day the NYSE is open but the bond
  market is closed; AggBond, Treasury and Corporate have a return of exactly 0 on these 67 days.
- **Time zones.** EAFE and EM close before the US market, which lowers their measured daily
  correlations with the US assets.

## 3. Features

Code: `src/features.py`.

### 3.1 Return features, per asset, on daily excess returns

| Feature | Half-lives (trading days) |
|---|---|
| Log downside deviation, log sqrt(EWM of min(r, 0)²) | 5, 21 |
| EWM average excess return | 5, 10, 21 |
| EWM Sortino ratio (EWM average / downside deviation, same half-life) | 5, 10, 21 |

- Backward-looking only, so computed once on the full sample. Infinite values in the first days
  (no negative return yet) are set to missing.
- Jump model: the two downside deviation features are excluded for AggBond, Treasury and Gold.
  XGBoost uses all eight for every asset.

### 3.2 Macro features, common to all assets, used by XGBoost only

| Feature | Series | Transformation |
|---|---|---|
| 2-year yield | FRED DGS2 | Daily difference, EWM half-life 21 |
| Yield curve slope | FRED T10Y2Y | Level, EWM half-life 10 |
| Yield curve slope | FRED T10Y2Y | Daily difference, EWM half-life 21 |
| VIX | FRED VIXCLS | Daily log difference, EWM half-life 63 |
| Stock-bond correlation | S&P 500 and AggBond | Rolling 252-day correlation of daily returns |

- The transformations are computed on each FRED series' own observation dates; the result is
  aligned to the trading calendar with the last available value.
- **Publication lag.** The four FRED-based features are lagged by one trading day: the value
  used on day t is the value for day t−1 **(own choice)**, because the forecast made at the
  close of day t is used before the official yields and VIX close of day t are known.
- The stock-bond correlation uses our own returns and is not lagged, like the return features.

### 3.3 Preprocessing

- Jump model: each feature is clipped at mean ± 3 standard deviations and then standardised to
  mean 0 and standard deviation 1, both fitted on the training window only (`src/regimes.py`,
  `preprocess`).
- XGBoost: no clipping or standardisation (trees are invariant to monotone rescaling).

## 4. Regime identification: jump model

Code: `src/regimes.py`, `1_Identification/01_regimes.ipynb`.

| Item | Choice |
|---|---|
| Model | Statistical jump model, `jumpmodels.JumpModel` 0.1.1, 2 states, discrete (`cont=False`) |
| Objective | Σ_t ‖x_t − θ_{s_t}‖² / 2 + λ · (number of switches) |
| Estimation | Coordinate descent: centroids given the states, then states given the centroids by dynamic programming |
| Initialisation | k-means++, 10 initialisations (`n_init=10`); the fit with the lowest objective is kept |
| Convergence | Stops when the states are unchanged or the objective improves by at most `tol=1e-8`; at most `max_iter=1000` iterations |
| Empty state | If a state receives no days, it stays empty. The remaining state then has the higher cumulative excess return and is labelled bull, so all days are bull |
| State labels | Sorted by cumulative excess return over the window (`sort_by="cumret"`): 0 = bull (higher), 1 = bear |
| Labels used | In-sample labels of the model fitted on each training window (`labels_`); they are the targets of XGBoost and are never used as forecasts |
| Random state | 0 |
| Jump penalty grid Λ | 0 and 9 values evenly spaced on a log scale from 1 to 100: 0, 1, 1.78, 3.16, 5.62, 10, 17.8, 31.6, 56.2, 100 **(own choice)** |
| Minimum data | A fit is skipped if the asset has less than 90 % of a full training window of feature days |

Saved per asset: `results/jm_labels/<asset>.pkl` with the labels of all 50 refit dates × 10
penalties (`labels`) and a fit summary (`summary`). In the distributed files the summary holds the
number of days, bear share, number of switches and objective value; the per-window mean returns
of each regime are removed (Section 13).

## 5. Regime forecasting: XGBoost

Code: `src/prediction.py`, `2_Prediction/02_xgboost.ipynb`.

| Item | Choice |
|---|---|
| Model | `xgboost.XGBClassifier` 3.4.1 with default hyperparameters, `random_state=0`, `n_jobs=1` |
| Features | The 8 return features of the asset and the 5 macro features (13) |
| Training pairs | (features on day t, jump model label on day t+1), both in the training window. Implemented as `X_prev = X.shift(1)`: row d holds the features of day d−1 |
| One regime only | If the labels of a window contain one regime only, no model is trained and the forecast is that regime with probability 1 or 0 |
| Output | Probability of a bear regime on each day until the next refit date |
| Smoothing | Exponentially weighted mean of the probabilities with half-life h ∈ {0, 2, 4, 8} days (h = 0: no smoothing). The smoothing is applied to the continuous out-of-sample series from 2002, so it runs across refit dates and uses past forecasts only |
| Choice of h | Once per asset on the first validation window (2002-01-01 to 2006-12-31), kept for the whole test period: for each h, the Sharpe ratio of the 0/1 strategy (Section 8) is computed for every λ and averaged over the 10 penalties; the h with the highest average is chosen **(own choice of rule)** |
| Classification | Bear if the smoothed probability exceeds 0.5 |

Saved: `results/xgb_proba/<asset>.pkl` (bear probabilities for every λ, 2002–2026) and
`results/forecasts/regime_forecasts.pkl` (the final forecasts: smoothed probability, bear
indicator, chosen λ per refit date and chosen h per asset).

## 6. Walk-forward setup

| Item | Choice |
|---|---|
| Training window | Rolling, 11 years before each refit date (the refit date itself is excluded) |
| Validation window | 5 years before each refit date |
| Refit dates | 1 January and 1 July; 50 refit dates from 2002-01-01 to 2026-07-01 |
| First forecast | 2002-01-01 (start of the first validation window) |
| Out-of-sample test | 2007-01-01 to 2026-09-30: 4,967 trading days (2007-01-03 to 2026-09-30), 40 refit dates |
| Forecast horizon | One trading day: the forecast made at the close of day t sets the position on day t+1 |

## 7. Selection of the jump penalty

- At each refit date from 2007-01-01, λ is chosen per asset as the value with the highest Sharpe
  ratio of the 0/1 strategy (Section 8) over the preceding 5-year validation window, with the
  forecasts smoothed by the asset's chosen h. The chosen λ is used for the next six months.
- Ties are broken by the lowest λ. A strategy that is in the risk-free asset on every day of the
  window has a Sharpe ratio of 0.
- The forecasts for each λ are computed once for 2002–2026 and reused for every validation
  window. This gives the same forecasts as recomputing them at each refit date, since every
  forecast uses only data before its own day. The 0/1 returns are computed on the whole period
  and then cut, so a validation window does not start with an artificial purchase.

Code: `src/prediction.py`, `select_halflife`, `select_jump_penalty`, `final_forecasts`.

## 8. 0/1 strategy

- Fully invested in the asset on days forecast bull, in the risk-free asset on days forecast bear.
- One-way transaction cost: 5 bp per unit of turnover; the first day counts as a purchase from
  cash if the position is 1.

Code: `src/prediction.py`, `strategy_01`. For the reported single-asset results (Section 12.24)
the same strategy is run through the portfolio backtest.

## 9. Portfolios

Code: `src/portfolios.py`; main results in `3_Allocation/03_portfolios.ipynb`.

The allocation step compares the **aggregate universe** (12 assets, one S&P 500 forecast) with the
**sector universe** (21 assets, ten sector forecasts). In both, the portfolios use the regime
forecasts of Sections 4–7 (JM-XGB): EW, MinVar and MV in each universe and grouped EW in the
sector universe (Section 12.15), seven portfolios.

### 9.1 Optimisation (MinVar and MV)

maximise  wᵀμ − γ_risk · wᵀΣw − γ_trade · a · ‖w − w_pre‖₁
subject to  0 ≤ w ≤ 0.40,  1ᵀw ≤ 1

- w: weights of the risky assets; the risk-free asset gets 1 − 1ᵀw (no leverage, long only).
- μ: daily excess return forecasts (Section 9.3); Σ: EWM covariance matrix of daily excess
  returns with half-life 252 days; a = 5 bp; w_pre: the weights at the end of the previous day
  after they have drifted with that day's returns.
- Solved every day with `cvxpy` and the Clarabel solver. A ridge of 1e-12 is added to Σ for the
  Cholesky factorisation.

### 9.2 Timing

The weights for day d are set at the close of day d−1, using the regime forecast for day d and
μ and Σ estimated from data up to and including day d−1. The portfolio excess return on day d is
wᵀr_d − a · ‖w − w_pre‖₁, with r_d the assets' excess returns. The backtest starts from 100 % in
the risk-free asset, so the first day pays the cost of buying in. Rebalancing is daily.

### 9.3 The portfolios

| Portfolio | Expected returns μ (daily) | γ_risk | γ_trade |
|---|---|---|---|
| EW (JM-XGB) | – (1/N among the assets forecast bull) | – | – |
| Grouped EW (JM-XGB) | – (Section 12.15) | – | – |
| MinVar (JM-XGB) | 0.001 if bull, 0 if bear | 10 | 1 |
| MV (JM-XGB) | The asset's average daily excess return on the days of the latest training window that the jump model (with the chosen λ) labelled as the forecast regime; 0 if that regime does not occur in the window; at least −0.001 in the bear regime | 10 | 1 |

**Cash rule.** 100 % in the risk-free asset when few assets are forecast bull. Aggregate universe:
3 or fewer of 12 (25 %). Sector universe: **5 or fewer of 21 (own choice: the same share,
rounded)**. Grouped EW counts the 12 groups (3 or fewer).
For MinVar and MV the rule is applied after the optimisation.

`3_Allocation/03a_sector_universe_backtests.ipynb` and `5_Extensions/05_extensions.ipynb` also
compute the same portfolios without forecasts (EW: 1/N; MinVar: μ = 0.001 for all assets,
γ = (10, 0); MV: EWM mean of excess returns with half-life 5 years, γ = (5, 0)), a 60/40 fixed-mix
benchmark and the versions within the investment mandate (Section 12.1). These are not reported
in the thesis and are not used by the reported tests.

### 9.4 Performance measures

Annualised excess return (daily mean × 252), annualised volatility (daily standard deviation,
ddof = 1, × √252), Sharpe ratio (their ratio), maximum drawdown of the total-return wealth curve,
Calmar ratio (annualised excess return / |maximum drawdown|), one-way turnover (½ ‖w − w_pre‖₁ per
day, mean × 252) and average exposure 1ᵀw. All returns are net of transaction
costs. Code: `src/portfolios.py`, `performance`.

## 10. Evaluation

| Item | Choice |
|---|---|
| Period | 2007-01-03 to 2026-09-30 (4,967 trading days) |
| Sharpe ratio differences | Studentised circular block bootstrap of Ledoit & Wolf (2008), block length by their Algorithm 3.1; two-sided p-value and symmetric 95 % interval (Section 10.1) |
| Regime separation | Mean excess return on bull-forecast minus bear-forecast days: OLS of the daily excess return on a constant and a bull dummy, Newey–West (Bartlett) standard errors with lag ⌊4(T/100)^(2/9)⌋ = 9 for T = 4,967 (`src/evaluation.py`, `regime_separation`) |
| Multiple testing | Holm (1979) adjustment where several series are tested together (stated with each table) |

### 10.1 Sharpe ratio test: Ledoit & Wolf (2008)

Code: `src/evaluation.py`, `sharpe_difference_test` and `calibrate_block_length`. Page numbers
refer to Ledoit, O. & Wolf, M. (2008), Robust performance hypothesis testing with the Sharpe
ratio, *Journal of Empirical Finance* 15, 850–859.

**From the article**

| Element | Choice | Page |
|---|---|---|
| Parameter | Δ = Sh_a − Sh_b = f(v), v = (μ_a, μ_b, γ_a, γ_b) with uncentred second moments, so σ = √(γ − μ²) (no degrees-of-freedom correction) | 851, eq. 1–2 |
| Standard error, original data | Delta method, s(Δ̂) = √(∇f(v̂)′ Ψ̂ ∇f(v̂) / T) | 852, eq. 4–5 |
| Ψ̂ (original data) | HAC estimate of the long-run covariance of y_t = (r_ta − μ̂_a, r_tb − μ̂_b, r_ta² − γ̂_a, r_tb² − γ̂_b), prewhitened Quadratic-Spectral kernel (Andrews & Monahan, 1992), factor T/(T − 4) | 852, 854 |
| Resampling | Circular block bootstrap (Politis & Romano, 1992) of pairs of days, fixed block length b | 854 |
| Standard error, bootstrap data | Block standard error: ζ_j = b^(−1/2) Σ y*_t over block j, Ψ̂* = (1/l) Σ ζ_j ζ_j′, l = ⌊T/b⌋ | 854 |
| Test | Inverts a two-sided bootstrap interval; resamples the observed data | 853 |
| Interval | Symmetric studentised: Δ̂ ± z* s(Δ̂), z* from the distribution of \|Δ̂* − Δ̂\| / s(Δ̂*) | 853, eq. 6–7 |
| p-value | PV = (#{d*_m ≥ d} + 1)/(M + 1), d = \|Δ̂\|/s(Δ̂); two-sided | 855, eq. 9 |
| Block length | Algorithm 3.1: fit a semi-parametric model, simulate K pseudo series, estimate the coverage of the 95 % interval for each candidate b, choose the b with coverage closest to 95 % | 854–855 |
| Semi-parametric model | VAR(1) with intercept; residuals resampled with the stationary bootstrap, mean block length 5 | 855 fn. 10, 856, 858 |
| Pseudo parameter | Coverage measured for Δ̂ of the observed data | 854 |

**Implementation choices**

| Element | Choice | Reason |
|---|---|---|
| Candidate block lengths | {1, 2, 5, 10, 21, 42, 63} trading days | The article's grid is for 120 monthly observations; ours has about 5,000 daily observations. The coverage of every candidate is reported |
| M (final inference) | 10,000 | The article uses 4,999 in its applications |
| z* | The k-th largest bootstrap statistic, k = ⌊α(M + 1)⌋ (k = 500 for M = 10,000) | The interval excludes 0 exactly when PV ≤ α |
| M within the calibration | 499 | The article's M in its simulation study |
| K | 1,000 pseudo series | The article's lower limit; computing time |
| HAC bandwidth | Andrews (1991) automatic bandwidth for the QS kernel, S_T = 1.3221(α̂(2)T)^(1/5), from AR(1) fits to the prewhitened series with equal weights; singular values of the prewhitening VAR(1) matrix capped at 0.97 | Standard choices of the cited papers |
| Pseudo series | VAR recursion started at the sample mean, 100 burn-in days discarded | Not specified in the article |
| Bootstrap samples | ⌈T/b⌉ blocks cut to T days; Ψ̂* from the ⌊T/b⌋ whole blocks | Not specified in the article |
| Data check | Both series must have identical dates and no missing values | |
| Seed | 0 for the calibration and the final bootstrap | Reproducibility |

The Sharpe ratios reported by the test use the standard deviation without degrees-of-freedom
correction, so they can differ from those of Section 9.4 in the third decimal.

### 10.2 Stationary block bootstrap

Stationary block bootstrap (Politis & Romano, 1994), mean block length 21 days, 10,000 samples,
both series resampled on the same days; not studentised. Used for the information-ratio test of
the sector rotation (Section 12.13; thesis Appendix D.3.4). Code: `src/evaluation.py`,
`stationary_bootstrap_indices`.

## 11. Robustness checks

**Regime forecasts** (thesis Section 5.4). All variants keep the test period, the 0.5 threshold and the 5 bp cost, and are evaluated with
the measures of Sections 12.22–12.24 (forecast characteristics, sector agreement, conditional
returns and volatility with Holm, relative returns, cross-sectional spread, 0/1 versus
buy-and-hold Sharpe ratios; no Ledoit–Wolf test). Thesis Tables 5.7 and 5.8.

- **No smoothing (h = 0)** for all 22 series, with the λ chosen in the main specification (λ is
  not reselected). `2_Prediction/smoothing_h0.py`.
- **Neighbouring jump penalty:** at each refit date the grid value one step below or above the
  chosen λ (the endpoints are kept at the ends of the grid), with the asset's chosen h.
  `2_Prediction/lambda_neighbours.py`.
- **Window lengths** (training/validation years), one dimension changed at a time:
  - 11/3: the probabilities of the main specification; h chosen on 2004-01-01 to 2006-12-31 and
    λ on the preceding 3 years.
  - 8/5: new jump model labels and XGBoost forecasts with an 8-year training
    window (`2_Prediction/run_window_labels.ipynb`, `run_window_forecasts.py`); h and λ as in the
    main specification. A refit is skipped if the asset has less than 90 % of a full window.
  - Longer training windows are not possible: with data from 1990 and the first forecast in
    2002, 11 years is the longest window.
  - Evaluation: `2_Prediction/window_forecast_robustness.py`, which also checks that the 11/5
    run reproduces the saved forecasts exactly.

### 11.1 Threshold of the cash rule (comparison of the universes)

**Added 2026-12-10, after the main results had been seen; written down before it was run.**
Robustness of the comparison of the aggregate and the sector universe (Chapter 6 of the thesis)
to the threshold of the cash rule. Thesis Section 6.5.1, Tables 6.6 and F.4, Figure 6.2.
`3_Allocation/04_robustness.ipynb`, R1. The seven portfolios (EW, MinVar and MV in both
universes, grouped EW); forecasts and all other settings as in the main specification. The
sector threshold is 21/12 times the aggregate threshold, rounded down, as in the main
specification; grouped EW counts its 12 groups and uses the aggregate threshold.

| Variant | Aggregate (of 12) | Sector (of 21) | Grouped EW (of 12 groups) |
|---|---|---|---|
| No cash rule | – | – | – |
| ≈ 1/6 | ≤ 2 | ≤ 3 | ≤ 2 |
| ≈ 1/4 (main) | ≤ 3 | ≤ 5 | ≤ 3 |
| ≈ 1/3 | ≤ 4 | ≤ 7 | ≤ 4 |
| ≈ 1/2 | ≤ 6 | ≤ 10 | ≤ 6 |
| Same count | ≤ 3 | ≤ 3 | ≤ 3 |

Reported: Sharpe ratio, maximum drawdown and share of days fully in cash per portfolio, and the
Sharpe difference sector minus aggregate (grouped EW minus aggregate EW). "Days in cash" is the
share of days with a summed risky weight below 1e-9, i.e. days fully in cash, which for MinVar
and MV can also occur without the cash rule. All variants are reported. No new significance
tests.

### 11.2 Transaction costs (comparison of the universes)

**Added 2026-12-10, after the main results and Section 11.1 had been seen; written down before
it was run.** Thesis Section 6.5.2, Table F.5, Figure 6.3. `3_Allocation/04_robustness.ipynb`,
R2. One-way transaction cost κ = 0, 2, 10 and 20 bp (main: 5 bp), charged on the weights and
trades of the main specification: the excess return of the main backtest minus (κ − 5 bp) ×
turnover, which is exact. A second version, in which MinVar and MV are re-optimised with κ in the
trading term, was also run in the working repository; it is not reported in the thesis and not
included here. Reported: Sharpe ratio per portfolio and the Sharpe difference sector minus
aggregate (grouped EW minus aggregate EW). No significance tests.

### 11.3 Sub-periods (comparison of the universes)

**Added 2026-12-10, after the main results and Sections 11.1–11.2 had been seen; written down
before it was run.** Thesis Section 6.5.3, Table 6.7. `3_Allocation/04_robustness.ipynb`, R3.
The main backtests of the seven portfolios are evaluated on sub-periods of the test period, in
two splits fixed in advance:

| Split | Sub-periods | Why |
|---|---|---|
| Three periods | 2007-01-01–2012-12-31, 2013-01-01–2019-12-31, 2020-01-01–2026-09-30 | Market phases: financial and euro crisis; calm bull market with low rates; covid, inflation and rate rises (2022) |
| Two halves | 2007-01-01–2016-12-31, 2017-01-01–2026-09-30 | Neutral split in two halves of about 10 years, not chosen from market events |

Nothing is rerun: each sub-period is a slice of the daily returns of the main backtests, so
weights, costs and drift at the start of a sub-period are those of the main backtest. Reported
per sub-period: annualised excess return, volatility, Sharpe ratio, maximum drawdown within the
sub-period and share of days fully in cash, and the Sharpe difference sector minus aggregate
(grouped EW minus aggregate EW). No significance tests: with 6–10 years per sub-period the
standard error of an annualised Sharpe ratio is about 0.3–0.4.

## 12. Additional analyses

The analyses below are reported in the thesis. They use the forecasts of Sections 4–7 unless
stated otherwise. Numbers not listed (12.3–12.9, 12.11, 12.12, 12.14, 12.16, 12.19, 12.20,
12.25, 12.26) refer to exploratory analyses that are not part of the thesis; some functions in
`src/` belong to them and are kept unchanged but are not used in this repository.

### 12.1 Investment mandate (computed, not reported)

The notebooks that produce the inputs of the Sharpe ratio tests also run every portfolio within
asset-class ranges: Equities 45–65 %, Bonds 30–50 %, Alternatives 0–15 %, Cash 0–10 %, with at
most 40 % per asset. MinVar and MV add the ranges as constraints and drop the cash rule; EW
projects its weights onto the ranges. These results are not reported in the thesis.

### 12.2 Aggregate universe (12 assets)

The S&P 500 replaces the ten sectors; everything else (data, period, models, settings) is the
same. The S&P 500's labels and forecasts are those of Sections 4–7. Cash rule: 3 or fewer of 12
assets bull. Code: `3_Allocation/03_portfolios.ipynb` (and `5_Extensions/05_extensions.ipynb`,
whose backtests are identical and are read by the tests).

### 12.10 Hidden Markov model benchmark

A univariate Gaussian HMM per return series as a benchmark regime model (thesis Section 5.4.3, Table E.7,
Figures 5.6, E.5, E.6, and Section 6.5.4, Table 6.8). Code: `src/hmm.py`, `2_Prediction/02c_hmm.ipynb`, `3_Allocation/hmm_portfolios.py`,
`4_Evaluation/hmm_ledoit_wolf_tests.py`.

- **Model:** 2 states, each with its own mean and variance (`hmmlearn` 0.3.3, `GaussianHMM`,
  diagonal covariance), estimated by EM. 10 starts whose initial means are two random days of the
  window; start and transition probabilities and variances initialised by hmmlearn; the fit with
  the highest log-likelihood is kept. At most 1,000 iterations, tolerance 1e-4. Start
  probabilities are estimated freely with the other parameters.
- **Input:** the daily total return of each of the 22 series, standardised with the training
  window's mean and standard deviation. Excess returns are used only for evaluation.
- **Walk-forward:** the 50 refit dates and 11-year windows of Section 6.
- **Bull and bear:** the most likely state path (Viterbi) in the training window; the state with
  the higher cumulative total return on its days is bull.
- **Forecast:** parameters frozen at the refit date; the forward filter, started at the
  beginning of the training window, gives P(state on day t | returns up to t), and the transition
  matrix turns it into P(bear on day t+1). Bear if this probability exceeds 0.5; no smoothing.
- **Portfolios:** the seven portfolios of Section 9 with the HMM forecasts. For MV, μ is the
  average excess return on the training-window days the HMM (Viterbi) assigned to the forecast
  regime, with the same floor. Ledoit–Wolf tests (Section 10.1) of the sector minus the aggregate
  universe for EW, MinVar and MV and of grouped EW minus aggregate EW, Holm-adjusted over these
  four; and of each HMM portfolio minus its JM-XGB counterpart (thesis footnote 10: Holm over all
  eleven).
- **MinVar without the cash rule** (thesis Section 6.5.4 and Table F.6; added after the results
  had been seen, descriptive): MinVar in both universes with the cash rule dropped (min_bull = 0,
  as "No cash rule" in Section 11.1), under JM-XGB and HMM forecasts. Ledoit–Wolf tests of sector
  minus aggregate without the cash rule (JM-XGB and HMM), and of HMM with minus without the cash
  rule in each universe; p-values unadjusted. Code: `4_Evaluation/minvar_cash_rule_tests.py`.

### 12.13 Sector rotation

Do the forecasts help choose between sectors when no cash is held (thesis Section 6.4.4, Table 6.5)?
Code: `5_Extensions/15_sector_rotation.ipynb`.

- Universe: the 10 sectors, always fully invested; no risk-free asset.
- **A. EW bull (daily):** each day, 1/N in the sectors forecast bull; 1/10 in each if none is
  bull. Benchmark: 1/10 in each sector, rebalanced daily.
- **B. Top 3 (monthly; thesis footnote 9):** on the first trading day of each month, equal
  weights in the 3 sectors with the lowest bear probability; weights drift within the month.
  Benchmark: monthly EW. (The notebook also computes a momentum top 3, which is not reported.)
- Costs 5 bp; start from cash (Section 9.2).
- Information ratio = Sharpe ratio of the daily active return (strategy minus benchmark), tested
  against 0 with the stationary bootstrap of Section 10.2 (block 21, 10,000 samples).
- Descriptive split of the active return between "crisis days" (at least 8 of 10 sectors
  forecast bear) and other days.
- **Supplement (added 2026-12-17, after the results had been seen; descriptive; thesis Table 6.5,
  before costs, and Table F.3):** A and its benchmark before transaction costs (saved weights times asset excess returns, without the
  5 bp cost term), with the IR test above; and the crisis days by number of bear sectors (8, 9,
  10): days, sectors held by A, share of days with the cash rule of the main portfolios active
  (fewer than 6 of the 21 assets bull), and the active return after and before costs. Code:
  `5_Extensions/scripts/sector_rotation_costs.py`, from the saved backtests; nothing is
  re-estimated or re-optimised.

### 12.15 Grouped EW

In EW the ten sectors receive 10/21 of the portfolio, against 1/12 for the S&P 500 in the
aggregate universe. Grouped EW keeps the sector universe and forecasts but weights it like the
12 assets: the ten sectors form one group and each other asset is its own group (12 groups). A
group is bull if its asset (or, for the sector group, at least one sector) is forecast bull; each
bull group gets 1/(number of bull groups), split equally over the bull sectors within the sector
group. Cash rule: 3 or fewer of the 12 groups bull. Code: `src/portfolios.py`, `run_grouped_ew`
(and `5_Extensions/17_grouped_ew.ipynb`, whose backtest is identical and is read by the tests).

### 12.18 Relative strength as an extra XGBoost feature

RS_{i,t} = Σ_{s=t−125}^{t} [ln(1 + r_{i,s}) − ln(1 + r_{S&P 500,s})] on total returns (126
trading days), lagged one day like the other features, added to XGBoost for each sector (14
features). The jump model labels, XGBoost settings, refits and the choice of h and λ are those of
Sections 4–7; the other 12 assets keep their main forecasts. **Added 2026-12-06, after the main
results had been seen. Exploratory.** Thesis Section 6.5.5 and Appendix G. Feature:
`src/features.py`, `relative_strength`.

- Forecasts and Table G.1 (agreement with the main forecasts; Sharpe ratios of buy-and-hold and
  of the 0/1 strategy on the main and on the RS forecast, as in Section 12.24):
  `5_Extensions/20_relative_strength.ipynb`. Probabilities and forecasts in
  `results/relative_strength/`.
- Portfolios and Table G.2: the seven portfolios with the RS forecasts of the sectors (and their
  chosen λ, also for the regime means of MV), all other settings as in the main specification;
  the aggregate portfolios are those of the main specification.
  `5_Extensions/21_relative_strength_portfolios.ipynb`.

### 12.21 Characteristics of the jump model labels

For each asset, refit date, penalty and regime, on the labelled days of the training window
(thesis Table 5.2): annualised mean and volatility of daily excess returns; average drawdown level
and average spell drawdown (maximum drawdown within each uninterrupted spell, index started at 1
the day before the spell); average spell length, number of spells and share of days (spells cut
by the window are included); switches per year. Summaries per asset and penalty: medians over the
50 windows; across assets: medians of these. Code: `1_Identification/regime_characteristics.py`.
The distributed `results/regime_characteristics.pkl` holds the summaries, not the per-window
statistics.

### 12.22 Characteristics of the out-of-sample forecasts

Per series over the test period (thesis Tables E.1, E.2, E.4, Figure 5.5): chosen h; median,
minimum and maximum of the 40 chosen λ; share of bear days; switches (total and per 252 days);
average length of bull and bear runs (runs cut by the ends of the test period are included);
annualised mean (× 252) and volatility (ddof = 1, × √252) of daily excess returns on bull- and
bear-forecast days. The forecast for day t is paired with the return of day t, as in the 0/1
strategy. Sectors: share of days on which a sector's forecast differs from the S&P 500's; shares
of days with all sectors bull, all bear or both; number of bear sectors per day. Code:
`2_Prediction/forecast_characteristics.py`.

### 12.23 Economic relevance of the forecasts: inference

Thesis Section 5.3.1 and Tables E.2 (tests), E.5 and 5.8. Code: `4_Evaluation/forecast_inference.py`.

- **Conditional excess returns** (22 series): regime separation test of Section 10; 95 %
  interval ± 1.96 SE; two-sided normal p-value; Holm over the 22 series. Lags 21 and 63 as
  sensitivity.
- **Volatility difference** (bear − bull): circular block bootstrap of the paired days, block
  length 21, 10,000 samples, seed 0; 95 % percentile interval; p-value 2·min(P*(Δ ≤ 0), P*(Δ ≥ 0));
  Holm over the 22 series.
- **Relative sector returns:** sector total return minus S&P 500 total return on the sector's own
  bull and bear forecast days; same regression and lag; Holm over the 10 sectors.
- **Cross-section:** on days with at least one bull and one bear sector, the equal-weighted mean
  total return of the bull sectors minus that of the bear sectors; Newey–West standard error with
  9 lags on the full calendar, other days contributing 0 (`masked_mean_hac`).

### 12.24 Single-asset performance: 0/1 versus buy-and-hold

Thesis Tables 5.5 and E.3. Both strategies are run through the portfolio backtest with one
risky asset (0/1: weight 1 when forecast bull, else 0; buy-and-hold: weight 1), so both start in
cash and pay 5 bp on the first day, and are measured as in Section 9.4. Sharpe ratio differences:
Ledoit–Wolf test of Section 10.1 with the same settings; Holm over the 22 tests. Code:
`4_Evaluation/single_asset_performance.py`.

### 12.27 Common sector forecast: assets or information?

Thesis Section 6.4.2 and Table 6.4 (cash-rule days: Section 6.4.3). Separates the effect of the assets from that of the sector
forecasts:

| Portfolio | Risky assets | US large-cap forecast | Cash rule |
|---|---|---|---|
| A. Aggregate universe | 12 (S&P 500 + 11) | S&P 500 | ≤ 3 of 12 bull |
| B. Common sector forecast | 21 (10 sectors + 11) | every sector gets the S&P 500 forecast | ≤ 5 of 21 bull |
| C. Sector universe (main) | 21 (10 sectors + 11) | each sector its own | ≤ 5 of 21 bull |

In B everything is as in C except the sector forecasts. For MV, a sector's μ is its average daily
excess return on the training-window days that the S&P 500's jump model (with the S&P 500's
chosen λ) labelled bull or bear, selected by the S&P 500's forecast. Ledoit–Wolf tests of B − A
and C − B for EW, MinVar and MV. Code: `5_Extensions/scripts/common_sector_forecast.py`,
`4_Evaluation/ledoit_wolf_tests.py`, `4_Evaluation/assets_vs_forecasts_table.py`.

### 12.28 Single-asset timing of the sectors: own forecast or LargeCap forecast?

**Added 2026-12-13, after the main results and Sections 12.24 and 12.27 had been seen.
Mechanism analysis:** it explains the single-asset results of Section 12.24 and does not
replace them. Thesis Tables 5.6 and E.6.

**Specification.** A third strategy, *0/1 index*, for each of the 10 sectors: in the sector on
days the LargeCap (S&P 500) JM-XGB forecast is bullish, in the risk-free asset otherwise. The
backtest, timing, 5 bp costs and measures are those of Section 12.24. Compared with the 0/1
strategy on the sector's own forecast (*0/1 own*); the two differ only on the days on which the
two forecasts disagree.

**Reported:** per sector, Sharpe ratio and maximum drawdown of 0/1 index and 0/1 own, the
difference own − index, and the median over the 10 sectors. **Tests** (added 2026-12-13, after
the table had been seen): Sharpe ratio of 0/1 own minus 0/1 index per sector, Ledoit–Wolf as
Section 10.1, Holm over the 10 sectors. Cached per sector in
`results/sharpe_tests/single_asset_own_vs_index/` (`python 4_Evaluation/single_asset_performance.py
--tests-index`). Tables: `4_Evaluation/tables/single_asset_own_vs_index.tex` (Table 5.6) and
`single_asset_own_vs_index_tests.tex` (Table E.6).

## 13. Distributed files and open points

**Not distributed.** The index data and everything from which they can be reconstructed at the
daily level: the processed returns, the daily portfolio backtests (asset returns can be solved
exactly from the daily weights, total returns and turnover), and the per-window mean returns of
each regime in the jump model and HMM fit summaries (`ret_bull`, `ret_bear`) and in
`regime_characteristics.pkl` (`stats`). Figures that plot index or portfolio paths are written
when the notebooks are run with the data. The aggregated portfolio results in
`results/aggregated/` were exported from the backtests.

**Open points.** The following differences between the documentation, the code and the thesis
were found when this repository was prepared. The implementation has not been changed.

1. **Table 5.2, note.** The note says that each measure is the median over the 50 windows per
   series and then the median over the 22 series. This holds for volatility, spell drawdown and
   the bear share. The average durations and switches per year in the table are medians pooled
   over all series and windows (`regime_characteristics.pkl`, `persistence`); the two-step
   medians differ slightly (e.g. bull duration 290 instead of 315 days at λ = 100, switches 28.4
   instead of 28.3 at λ = 0).
2. **Sharpe ratios in Table F.2.** The Ledoit–Wolf test (Section 10.1) computes Sharpe ratios
   without degrees-of-freedom correction; MinVar, sector universe: 0.893 in
   `results/sharpe_tests/ledoit_wolf.pkl` against 0.892 in Tables 6.2, 6.8 and F.2 (Section 9.4,
   ddof = 1). The differences ΔSR and the tests are unaffected at the reported precision.
3. **Laura's saved results.** The test results of Table E.6 and the relative-strength
   forecasts of Appendix G were recomputed for this repository with the code of the working
   repository (same seeds); see `MISSING_FILES.md` for any differences from the thesis.
