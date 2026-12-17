# Missing files

Results reported in the thesis whose code or output is not yet in this repository. To be added
before publication.

| Thesis | Content | Missing |
|---|---|---|
| Table 5.6 | 0/1 strategy on the sector's own forecast versus on the S&P 500 forecast | Script and saved result |
| Section 5.4.4 | Relative strength as an extra XGBoost feature (design_choices.md, Section 12.18) | Notebook/script and saved probabilities (`config.RS_DIR`). The feature itself is in `src/features.py` |
| Figure 6.2, Table F.3 | Cash rule threshold (Section 6.5) | Script and aggregated results |
| Figure 6.3 | Transaction costs (Section 6.5) | Script and aggregated results |
| Table 6.8 | Sub-periods (Section 6.5) | Script and aggregated results |
| Figures E.3, E.4 | `jmxgb_regimes.pdf`: JM-XGB forecasts drawn on the index paths | Figure script that combines the panels (needs the index data, level 2). `2_Prediction/02_xgboost.ipynb` writes one panel per series to `2_Prediction/plots/oos_sector_regimes/xgb_<name>.pdf`; to confirm whether these are the panels of E.3/E.4 |

## To confirm

| Thesis | Question |
|---|---|
| Figures 5.6, E.5, E.6 | Made by `thesis/figures/hmm_figures.py`? The script reads the HMM forecasts and `behaviour.pkl` written by `2_Prediction/02c_hmm.ipynb` (level 2) |
| Figures E.1, E.2 | Panels made by `thesis/figures/jm_labels.py`? |
| Section 6.4.4, "82 %" | Which script or table this number comes from |
| Text numbers in Chapter 5 and Appendix E | None should come from the removed exploratory notebook `19_forecast_descriptives.ipynb`. The thesis values of Table E.3 were checked against `results/forecast_characteristics.pkl` |
