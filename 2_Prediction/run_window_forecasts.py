"""
XGBoost forecasts for the training-window robustness check (design_choices.md, Section 11).

Uses the jump model labels of other training windows (results/robustness_{years}_5/jm_labels,
written by 2_Prediction/run_window_labels.ipynb) and writes the bear probabilities to
results/robustness_{years}_5/xgb_proba. Everything else is as in 02_xgboost.ipynb.

Run from the project folder:  python 2_Prediction/run_window_forecasts.py 8 5
"""
import os
import sys
from pathlib import Path

for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(v, "1")

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src import config
from src.data import load_processed
from src.features import all_return_features, macro_features
from src.prediction import run_forecasts

windows = [int(y) for y in sys.argv[1:]] or [8]
returns, excess, rf, category = load_processed()
assets = [a for a in excess.columns if a not in config.EXCLUDE_ASSETS]
features = all_return_features(excess[assets])
macro = macro_features(returns)

for years in windows:
    base = config.RESULTS_DIR / f"robustness_{years}_5"
    print(f"=== {years}-year training window ===", flush=True)
    run_forecasts(features, macro, assets, out_dir=base / "xgb_proba", n_jobs=os.cpu_count(),
                  labels_dir=base / "jm_labels", train_years=years)
