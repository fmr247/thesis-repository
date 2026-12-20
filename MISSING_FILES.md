# Open points

Every table and figure in the final thesis now has its code in this repository. The points below
remain to be confirmed before publication. Table and figure numbers follow the final thesis.

## Differences from the thesis

The results of Tables 5.6, E.6, 6.7, F.4, F.5, F.6, G.1 and G.2 were recomputed from the code in
this repository (same seeds) and agree with the thesis to the printed precision, with one
exception:

| Thesis | Repository | Note |
|---|---|---|
| Table 6.7, MV, 2017–2026: ΔSR = −0.03 | −0.0245 (`results/aggregated/table_6_7_subperiods.csv`) | The thesis value is the difference of the rounded Sharpe ratios (0.63 − 0.60); the unrounded difference rounds to −0.02 |

## To confirm

| Thesis | Question |
|---|---|
| Figures 5.2, 5.6, E.1–E.6 | The scripts run and write the named files (level 2); the files were not compared visually with the thesis figures. `thesis/figures/hmm_figures.py` needs `results/hmm_univariate/behaviour.pkl`, written by `2_Prediction/02c_hmm.ipynb` |
| Text numbers in Chapter 5 and Appendix E | None should come from the removed exploratory notebook `19_forecast_descriptives.ipynb`. The thesis values of Tables E.1 and E.2 were checked against `results/forecast_characteristics.pkl` |
