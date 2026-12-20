# Asset-specific regime forecasts for a sector universe: replication package

Code and saved results for a master's thesis that extends the JM-XGB regime forecasts of
Shu, Yu & Mulvey (2025) from a single US large-cap index to the ten S&P 500 sectors.

- **Regime forecasts.** For each of 22 return series, a statistical jump model identifies bull
  and bear regimes. An XGBoost classifier then forecasts the next day's regime out of sample
  (2007-01-03 to 2026-09-30).
- **Portfolios.** The forecasts are used in equal-weight, minimum-variance and mean-variance
  portfolios for a sector universe (21 assets) and an aggregate universe (12 assets).

The method and every implementation choice are documented in [design_choices.md](design_choices.md).

## The index data are not included

The analysis uses daily total return indices from Bloomberg. They are licensed and are **not**
distributed. For the same reason, the repository does not include:

- the processed return series;
- the daily portfolio backtests, because the asset returns can be reconstructed from their
  weights, returns and turnover;
- any figure that plots an index or portfolio path.

See [data/README.md](data/README.md) for the exact file layout and how to obtain the data.

The repository includes everything derived from the data that does not reveal it:

- regime labels, regime forecasts and probabilities;
- fitted-model summaries and test statistics;
- aggregated portfolio results (performance tables and daily asset-class weights).

This is enough to view every reported table. Once you have the index data, it is also enough to
rerun every allocation and evaluation step without re-estimating the models.

## Three levels of replication

| Level | Needs | What you can do |
|---|---|---|
| **1. Inspect** | this repository | Open `results_overview.ipynb`. It shows the reported tables and the data-free figures from the saved outputs and re-estimates nothing (runs in about a minute) |
| **2. Rerun from saved model outputs** | + licensed index data (`data/raw/asset_data.csv`) and the VIX series | Rebuild the processed data, then rerun the portfolios, robustness checks, tests and figures. The models are **not** refitted: the notebooks load the saved jump-model labels, XGBoost probabilities and HMM fits |
| **3. Full re-estimation** | as level 2 | Delete the saved model outputs (see below) and refit every jump model, XGBoost classifier and HMM |

Throughout this README:

- **shown** means read from a saved file;
- **regenerated** means rebuilt from saved model outputs;
- **recomputed** means computed again from the index data.

### Level 1

```bash
pip install -r requirements.txt
jupyter notebook results_overview.ipynb
```

The notebook:

- **shows** Tables 4.3/C.2, 5.2, 5.4–5.8, 6.2–6.5, 6.7, 6.8, E.1–E.7, F.1–F.6, G.1 and G.2,
  and the numbers of Section 5.4.3 and footnotes 9 and 10;
- **regenerates** Figures 5.5 and 6.1 from the saved forecasts and asset-class weights, and
  Figures 6.2 and 6.3 from the aggregated robustness results;
- ends with a list of the figures that need the licensed index data (level 2).

### Level 2

1. Put the Bloomberg export in `data/raw/asset_data.csv`. For the VIX series, either put it in
   `data/raw/fred/VIXCLS.csv` or set a FRED API key so it is downloaded (see
   [data/README.md](data/README.md)):

   ```bash
   export FRED_API_KEY=your_key
   ```

2. Run the steps below in order. Every notebook finds the repository root by itself. Each
   modelling step loads the saved model outputs if they exist and fits only what is missing.

| # | Step | Model outputs | Thesis results (recomputed) |
|---|---|---|---|
| 1 | `0_Data/00_data.ipynb` | writes `data/processed/` | Tables 4.3, C.2, Figures 4.1, 4.2, C.1 |
| 2 | `1_Identification/01_regimes.ipynb` | loads `results/jm_labels/` | labels used by the later steps |
| 3 | `2_Prediction/02_xgboost.ipynb` | loads `results/xgb_proba/`, regenerates `results/forecasts/regime_forecasts.pkl` | forecasts used by the later steps |
| 4 | `2_Prediction/02b_tree_example.ipynb` | refits one XGBoost model (Financials, 2007-01-01) | Figures 5.3, 5.4 |
| 5 | `2_Prediction/02c_hmm.ipynb` | loads `results/hmm_univariate/`, writes the HMM forecasts | Section 5.4.3, Table E.7, Figure 5.6 (panel `hmm_LargeCap.pdf`) |
| 6 | `python 1_Identification/regime_characteristics.py` | | Table 5.2 |
| 7 | `python 2_Prediction/forecast_characteristics.py` | | Tables E.1, E.2, E.4, Figure 5.5 |
| 8 | `python 4_Evaluation/forecast_inference.py` | | Section 5.3.1, tests of Table E.2, Table E.5 |
| 9 | `python 4_Evaluation/single_asset_performance.py` (after `--tests` and `--tests-index`) | | Tables 5.5, 5.6, E.3, E.6 |
| 10 | `python 2_Prediction/smoothing_h0.py`, `lambda_neighbours.py`, `window_forecast_robustness.py` | | Tables 5.7, 5.8 |
| 11 | `3_Allocation/03a_sector_universe_backtests.ipynb` | | sector-universe backtests, input to 12–20 |
| 12 | `5_Extensions/05_extensions.ipynb` | | aggregate-universe backtests, input to 13–20 |
| 13 | `5_Extensions/17_grouped_ew.ipynb` | | grouped EW (Section 6.1) |
| 14 | `python 5_Extensions/scripts/common_sector_forecast.py` | | Table 6.4 |
| 15 | `3_Allocation/03_portfolios.ipynb` | | Tables 6.2, 6.3, Figure 6.1 |
| 16 | `python 4_Evaluation/ledoit_wolf_tests.py` | | Table F.2, p-values of Table 6.4 |
| 17 | `3_Allocation/04_robustness.ipynb` | | Tables 6.6, 6.7, F.4, F.5, Figures 6.2, 6.3 |
| 18 | `python 3_Allocation/hmm_portfolios.py`, `python 4_Evaluation/hmm_ledoit_wolf_tests.py`, then `python 4_Evaluation/minvar_cash_rule_tests.py` | | Section 5.4.3, Table 6.8, footnote 10, Table F.6 |
| 19 | `python 3_Allocation/portfolio_weights_table.py`, `python 4_Evaluation/assets_vs_forecasts_table.py` | | Tables F.1, 6.4 (LaTeX) |
| 20 | `5_Extensions/15_sector_rotation.ipynb`, then `python 5_Extensions/scripts/sector_rotation_costs.py` | | Table 6.5, footnote 9, Table F.3 |
| 21 | `5_Extensions/20_relative_strength.ipynb`, then `21_relative_strength_portfolios.ipynb` | loads `results/relative_strength/xgb_proba/` | Section 6.5.5, Tables G.1, G.2 |
| 22 | `python thesis/figures/jm_labels.py`, `python thesis/figures/hmm_figures.py` | | Figures 5.2, E.1, E.2 and E.3–E.6 |

The Ledoit–Wolf tests in steps 9, 16 and 18 skip tests that are already saved in
`results/sharpe_tests/`, so these steps reuse the saved test results by default. Delete those
files to rerun the block-length calibration, which takes several hours. Notebook
`5_Extensions/17_grouped_ew.ipynb` always reruns its own Ledoit–Wolf tests, so it takes an hour
or more.

Notebooks `03a`, `05` and `17` also compute portfolios without regime forecasts, a 60/40
benchmark and portfolios within an investment mandate. These are not reported in the thesis and
not used by the reported results (design_choices.md, Section 9.3).

**Before committing after a level 2 run:** the outputs that reveal the index data are listed in
`.gitignore` (processed data, backtests, figures with index paths). Two more things change when
the steps are run with the data, and they must not be committed:

- `results/regime_characteristics.pkl` then includes the per-window regime returns (`stats`);
- the notebooks then contain cell outputs computed from the data.

Restore both with `git checkout` and clear the notebook outputs, for example with
`jupyter nbconvert --clear-output --inplace`.

### Level 3

Delete the saved model outputs and run level 2 again. The notebooks then refit the models with
fixed seeds:

```bash
rm -r results/jm_labels results/xgb_proba results/hmm_univariate results/forecasts results/sharpe_tests \
      results/relative_strength
```

| Model | Refitted by |
|---|---|
| Jump models (22 series × 50 refits × 10 penalties) | `1_Identification/01_regimes.ipynb` |
| XGBoost (22 series × 50 refits × 10 penalties) | `2_Prediction/02_xgboost.ipynb` |
| HMM (22 series × 50 refits) | `2_Prediction/02c_hmm.ipynb` |
| XGBoost with relative strength (10 sectors × 50 refits × 10 penalties) | `5_Extensions/20_relative_strength.ipynb` |
| Window-length robustness (8-year training window) | `2_Prediction/run_window_labels.ipynb`, then `python 2_Prediction/run_window_forecasts.py` |

A full re-estimation takes many hours on a laptop.

The window-length robustness labels (`results/robustness_8_5/jm_labels/`) are not distributed.
Their XGBoost probabilities are, so Table 5.8 can be regenerated at level 2. The 11/3 variant uses
the probabilities of the main specification.

## Repository structure

```
├── README.md                  this file
├── design_choices.md          method and implementation choices (referred to by section in the code)
├── MISSING_FILES.md           open points to confirm before publication
├── requirements.txt           pinned package versions
├── results_overview.ipynb     level 1: the reported tables from the saved outputs
├── src/                       shared code
│   ├── config.py              every setting (dates, windows, grids, costs, paths)
│   ├── data.py                loading, trading calendar, returns, FRED
│   ├── features.py            return and macro features
│   ├── regimes.py             jump model, walk-forward
│   ├── prediction.py          XGBoost, smoothing, selection of h and λ, 0/1 strategy
│   ├── hmm.py                 HMM benchmark
│   ├── portfolios.py          backtests and performance measures
│   └── evaluation.py          Ledoit–Wolf test, bootstrap, Newey–West
├── 0_Data/                    data preparation and descriptive statistics (Chapter 4, Appendix C)
├── 1_Identification/          jump-model regimes
├── 2_Prediction/              XGBoost and HMM forecasts, robustness of the forecasts
├── 3_Allocation/              portfolios
├── 4_Evaluation/              statistical tests
├── 5_Extensions/              aggregate universe, grouped EW, common forecast, sector rotation
├── thesis/figures/            figure scripts that need the index data
├── data/
│   ├── README.md              data sources and layout
│   └── raw/fred/              FRED series DGS2, DGS3MO, T10Y2Y
└── results/                   saved model outputs and aggregated results
```

### results/

| Path | Content |
|---|---|
| `jm_labels/<asset>.pkl` | Jump-model labels (0 = bull, 1 = bear) on each training window, for every refit date and penalty; fit summary without regime returns |
| `xgb_proba/<asset>.pkl` | XGBoost bear probabilities, 2002–2026, for every penalty |
| `forecasts/regime_forecasts.pkl` | Final forecasts: smoothed probability, bear indicator, chosen λ and h |
| `hmm_univariate/<asset>.pkl` | HMM labels, forecasts and fit summary without regime returns |
| `robustness_8_5/` | XGBoost probabilities with an 8-year training window (Table 5.8) |
| `*.pkl` (top level) | Regime and forecast characteristics, inference, single-asset results, robustness |
| `relative_strength/` | XGBoost probabilities and final forecasts with relative strength for the 10 sectors (Appendix G) |
| `sharpe_tests/` | Ledoit–Wolf tests with calibrated block lengths (Tables 5.5, E.3, E.6, 6.4, 6.8, F.2, F.6) |
| `aggregated/` | Portfolio results as CSV, named after the thesis table: Tables 6.2–6.5, 6.7, 6.8, F.2–F.6, G.1, G.2, Figure 6.1 (daily asset-class weights) and Section 5.4.3 |

## Environment

The code uses Python 3.14 with the pinned packages in `requirements.txt`, and has been tested on
macOS.

- On Python 3.14, `hmmlearn` 0.3.3 has no wheel and is built from source, so a C compiler is
  needed.
- The portfolios are solved with `cvxpy` and the Clarabel solver.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reference

Shu, Y., Yu, C. & Mulvey, J. M. (2025). Dynamic asset allocation with asset-specific regime
forecasts. *Annals of Operations Research* 346, 285–318.
