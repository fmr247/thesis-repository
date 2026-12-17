"""
Average portfolio weight of each asset in the JM-XGB portfolios, aggregate and
sector universe, 2007-2026 (descriptive; added 2026-12-14 after the results).

Reads the JM-XGB backtests saved by 3_Allocation/hmm_portfolios.py
(results/hmm_univariate/portfolios.pkl) and writes
3_Allocation/tables/portfolio_weights.tex.
"""
import sys
import pickle
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import pandas as pd

from src import config
from src.data import load_processed

OUT = PROJECT / "3_Allocation" / "tables" / "portfolio_weights.tex"
COLUMNS = [("Aggregate", "EW"), ("Aggregate", "MinVar"), ("Aggregate", "MV"),
           ("Sector", "EW"), ("Sector (grouped)", "EW"), ("Sector", "MinVar"), ("Sector", "MV")]


def main():
    _, _, _, category = load_processed()
    with open(PROJECT / "results" / "hmm_univariate" / "portfolios.pkl", "rb") as f:
        bt = pickle.load(f)["backtests"]["JM-XGB"]

    weights = {}
    for key in COLUMNS:
        W = bt[key]["weights"].loc[config.TEST_START:config.TEST_END]
        weights[key] = W.mean()
    table = pd.DataFrame(weights)              # rows = assets (NaN if not in the universe)

    # Same order as the other tables of the thesis (config.ABBREVIATIONS).
    ordered = [a for a in config.ABBREVIATIONS if a in table.index]
    sectors = [a for a in ordered if category.get(a) == "Sector"]
    others = [a for a in ordered if a not in sectors and a != config.BENCHMARK]
    assert len(sectors) + len(others) + 1 == len(table), "an asset is missing from config.ABBREVIATIONS"
    order = sectors + [config.BENCHMARK] + others
    table = table.loc[order]
    us_large = table.loc[sectors + [config.BENCHMARK]].sum(min_count=1)
    cash = 1 - table.sum()

    def fmt(x):
        return "--" if pd.isna(x) else f"{100 * x:.1f}"

    def line(name, values):
        return f"{name} & " + " & ".join(fmt(v) for v in values) + r" \\"

    abbr = {**config.ABBREVIATIONS, config.BENCHMARK: "LargeCap"}
    body = [line(abbr.get(a, a), table.loc[a]) for a in sectors]
    body += [r"\midrule", line(abbr.get(config.BENCHMARK), table.loc[config.BENCHMARK]), r"\midrule"]
    body += [line(abbr.get(a, a), table.loc[a]) for a in others]
    body += [r"\midrule", line("US large cap in total", us_large), line("Risk-free", cash)]

    tex = "\n".join([
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Average portfolio weights of the JM-XGB portfolios (\%), 2007--2026}",
        r"\label{tab:portfolio_weights}",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Aggregate universe} & \multicolumn{4}{c}{Sector universe} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-8}",
        r"Asset & EW & MinVar & MV & EW & Grouped EW & MinVar & MV \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{\linewidth}\footnotesize",
        r"Average daily weight over the 4{,}967 trading days from 3 January 2007 to 30 September 2026, "
        r"in per cent of wealth. --: not in the universe. US large cap in total: LargeCap in the aggregate "
        r"universe, the sum of the ten sectors in the sector universe. Risk-free: the part of wealth not "
        r"held in risky assets, including the days on which the cash rule moves the portfolio fully "
        r"into the risk-free asset.",
        r"\end{minipage}",
        r"\end{table}",
        "",
    ])
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(tex)
    print(tex)


if __name__ == "__main__":
    main()
