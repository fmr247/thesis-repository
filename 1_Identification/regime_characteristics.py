"""
regime_characteristics.py
=========================
Descriptive statistics of the jump model labels (design_choices.md, Section 12.21).

For every asset (22), refit date (50) and jump penalty (10), on the in-sample labels of the
11-year training window: per regime (bull, bear) the annualised mean and volatility of the
daily excess return, two drawdown measures, spell length, number of spells and share of days;
per window the number of regime switches. Then the summaries of Section 12.21.

The labels and returns are only read. Run from the project folder:
    python 1_Identification/regime_characteristics.py
Writes results/regime_characteristics.pkl.
"""

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import numpy as np
import pandas as pd

from src import config
from src.data import load_processed

OUT_FILE = config.RESULTS_DIR / "regime_characteristics.pkl"
REGIMES = {0: "Bull", 1: "Bear"}
D = config.TRADING_DAYS


def window_statistics(lab, r):
    """
    Statistics of one fitted model.

    lab : Series of 0/1 labels on the labelled days of the window (0 = bull, 1 = bear)
    r   : Series of daily excess returns on the same days
    """
    lab = lab.astype(int).to_numpy()
    r = r.to_numpy(dtype=float)
    n = len(lab)

    # Spells: runs of consecutive labelled days with the same label.
    new = np.r_[True, lab[1:] != lab[:-1]]
    spell = np.cumsum(new) - 1
    spell_label = lab[new]
    spell_len = np.bincount(spell)

    # (a) Drawdown level from the running peak of the whole window (index starts at 1).
    idx = np.cumprod(1 + r)
    dd_level = idx / np.maximum.accumulate(np.maximum(idx, 1.0)) - 1

    # (b) Maximum drawdown within each spell (index restarts at 1 the day before each spell).
    g = pd.Series(1 + r).groupby(spell)
    cum = g.cumprod().to_numpy()
    peak = pd.Series(np.maximum(cum, 1.0)).groupby(spell).cummax().to_numpy()
    spell_mdd = pd.Series(cum / peak - 1).groupby(spell).min().to_numpy()

    out = {"Days": n, "Switches": int(new.sum() - 1), "Years": n / D}
    for k, name in REGIMES.items():
        m = lab == k
        s = spell_label == k
        out[f"{name} share"] = m.mean()
        out[f"{name} mean"] = r[m].mean() * D if m.any() else np.nan
        out[f"{name} vol"] = r[m].std(ddof=1) * np.sqrt(D) if m.sum() > 1 else np.nan
        out[f"{name} DD level"] = dd_level[m].mean() if m.any() else np.nan
        out[f"{name} spell DD"] = spell_mdd[s].mean() if s.any() else np.nan
        out[f"{name} spell length"] = spell_len[s].mean() if s.any() else np.nan
        out[f"{name} spells"] = int(s.sum())
    return out


def all_statistics():
    _, excess, _, _ = load_processed()
    rows = []
    for f in sorted(config.JM_LABELS_DIR.glob("*.pkl")):
        saved = pd.read_pickle(f)
        labels, summary = saved["labels"], saved["summary"]
        asset = summary["asset"].iloc[0]
        exret = excess[asset]
        for (refit, lam) in labels.columns:
            lab = labels[(refit, lam)].dropna()
            if lab.empty:
                continue
            rows.append({"Asset": asset, "Refit": refit, "Penalty": lam,
                         **window_statistics(lab, exret.loc[lab.index])})
    stats = pd.DataFrame(rows)
    stats["Switches per year"] = stats["Switches"] / stats["Years"]
    stats["Bear lower mean"] = stats["Bear mean"] < stats["Bull mean"]
    stats["Bear higher vol"] = stats["Bear vol"] > stats["Bull vol"]
    stats["Bear deeper DD level"] = stats["Bear DD level"] < stats["Bull DD level"]
    stats["Bear deeper spell DD"] = stats["Bear spell DD"] < stats["Bull spell DD"]
    stats["Mean diff (bull - bear)"] = stats["Bull mean"] - stats["Bear mean"]
    stats["Vol diff (bear - bull)"] = stats["Bear vol"] - stats["Bull vol"]
    return stats


PATTERNS = ["Bear lower mean", "Bear higher vol", "Bear deeper DD level", "Bear deeper spell DD"]
NUMERIC = ["Bull mean", "Bear mean", "Bull vol", "Bear vol", "Bull DD level", "Bear DD level",
           "Bull spell DD", "Bear spell DD", "Bull spell length", "Bear spell length",
           "Bull share", "Bear share", "Switches", "Switches per year"]


def summaries(stats):
    g = stats.groupby(["Asset", "Penalty"])
    per_asset = g[NUMERIC].median()                                  # median over refits
    share = g[PATTERNS].mean()                                       # share of refits
    per_asset = per_asset.join(share.add_suffix(" (share of refits)"))

    # Across assets, per penalty: pattern holds in the median, and in >= 90 % of refits.
    in_median = pd.DataFrame({
        "Bear lower mean": per_asset["Bear mean"] < per_asset["Bull mean"],
        "Bear higher vol": per_asset["Bear vol"] > per_asset["Bull vol"],
        "Bear deeper DD level": per_asset["Bear DD level"] < per_asset["Bull DD level"],
        "Bear deeper spell DD": per_asset["Bear spell DD"] < per_asset["Bull spell DD"],
    })
    counts = pd.concat({
        "In the median": in_median.groupby("Penalty").sum(),
        ">= 90 % of refits": (share >= 0.9).groupby("Penalty").sum(),
    }, axis=1)

    # Persistence by penalty (medians over assets and refits).
    persistence = stats.groupby("Penalty")[["Switches per year", "Bull spell length",
                                            "Bear spell length", "Bear share"]].median()

    # Stability: IQR over refits.
    iqr = lambda x: x.quantile(0.75) - x.quantile(0.25)
    stability = g[["Bear share", "Mean diff (bull - bear)", "Vol diff (bear - bull)"]].agg(iqr)

    # Naming: share of fits where the bear state has the HIGHER mean (sorted by cumulative return).
    naming = (stats["Bear mean"] > stats["Bull mean"]).groupby(stats["Penalty"]).mean()

    # Size of the return difference, per penalty, pooled over assets and refits (1,100 fits each):
    # medians of the annualised mean in each regime and of the pairwise difference (same fit), IQR.
    gp = stats.groupby("Penalty")
    diff = gp["Mean diff (bull - bear)"]
    returns = pd.DataFrame({
        "Bull mean (median)": gp["Bull mean"].median(),
        "Bear mean (median)": gp["Bear mean"].median(),
        "Difference (median)": diff.median(),
        "Difference Q1": diff.quantile(0.25),
        "Difference Q3": diff.quantile(0.75),
        "Fits": gp.size(),
    })
    returns["Difference IQR"] = returns["Difference Q3"] - returns["Difference Q1"]
    return {"per_asset": per_asset, "counts": counts, "persistence": persistence,
            "stability": stability, "naming": naming.rename("Bear mean > bull mean"),
            "returns": returns}


if __name__ == "__main__":
    stats = all_statistics()
    out = {"stats": stats, **summaries(stats)}
    pd.to_pickle(out, OUT_FILE)
    pd.set_option("display.width", 220)
    print(f"{len(stats)} fits, {stats['Asset'].nunique()} assets, "
          f"{stats['Refit'].nunique()} refits, {stats['Penalty'].nunique()} penalties")
    print(out["counts"].to_string())
    print(out["persistence"].round(2).to_string())
    print(out["naming"].round(3).to_string())
    print(out["returns"].round(3).to_string())
