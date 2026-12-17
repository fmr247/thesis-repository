# Data

The repository contains only the public FRED series. The index data are licensed and are not
included.

## Included

`data/raw/fred/`: daily FRED series, as downloaded for the thesis (public domain, U.S. Treasury
via FRED). Including them ensures that the results do not change with later FRED revisions.

| File | Series | Used for |
|---|---|---|
| `DGS3MO.csv` | 3-month Treasury constant maturity yield (%) | risk-free rate |
| `DGS2.csv` | 2-year Treasury constant maturity yield (%) | macro feature |
| `T10Y2Y.csv` | 10-year minus 2-year Treasury yield (pp) | macro features |

## Not included

**`data/raw/fred/VIXCLS.csv`** (CBOE Volatility Index, a macro feature). Cboe holds the
copyright, so the series is not redistributed. It is downloaded automatically the first time it
is needed if a FRED API key is set (free from <https://fred.stlouisfed.org/docs/api/api_key.html>):

```bash
export FRED_API_KEY=your_key
```

**`data/raw/asset_data.csv`** (licensed Bloomberg data). Daily index levels from 1989-12-29 to at
least 2026-09-30 (the sample ends on 2026-09-30, `config.END_DATE`). The file is read by
`src/data.py`, `load_raw_data`. Its layout is three header rows, then one row per weekday:

```
Ticker,SPTRCOND Index,SPTRCONS Index,...
category,Sector,Sector,...
short_name,Consumer Discretionary,Consumer Staples,...
1989-12-29,<level>,<level>,...
```

The first column holds the row labels (`Ticker`, `category`, `short_name`, then the dates). A
missing level is left empty. The columns, in this order:

| Bloomberg ticker | category | short_name |
|---|---|---|
| SPTRCOND Index | Sector | Consumer Discretionary |
| SPTRCONS Index | Sector | Consumer Staples |
| SPTRENRS Index | Sector | Energy |
| SPTRFINL Index | Sector | Financials |
| SPTRHLTH Index | Sector | Health Care |
| SPTRINDU Index | Sector | Industrials |
| SPTRINFT Index | Sector | Information Technology |
| SPTRMATR Index | Sector | Materials |
| SPTRRLST Index | Sector | Real Estate (read but excluded, `config.EXCLUDE_ASSETS`) |
| SPTRTELS Index | Sector | Communication Services |
| SPTRUTIL Index | Sector | Utilities |
| SPTR Index | Benchmark | S&P 500 |
| SPTRMDCP Index | Equity | MidCap |
| VEXMX US Equity | Splice | MidCap (pre-1991) |
| RU20INTR Index | Equity | SmallCap |
| GDDUEAFE Index | Equity | EAFE |
| MXEA Index + GDDUEAFE Index | Splice | EAFE (pre-1999) |
| GDUEEGF Index | Equity | EM |
| MXEF Index + GDUEEGF Index | Splice | EM (pre-1999) |
| LBUSTRUU Index | Bond | AggBond |
| LUTLTRUU Index | Bond | Treasury |
| SPBDUSLT Index | Splice | Treasury (pre-1994) |
| IBOXHY Index | Bond | HighYield |
| VWEHX US Equity | Splice | HighYield (pre-1999) |
| LUACTRUU Index | Bond | Corporate |
| DJUSRET Index | Alternative | REIT |
| FRESX US Equity | Splice | REIT (pre-1992) |
| DBLCDBCT Index | Alternative | Commodity |
| XAU Curncy | Alternative | Gold |

The `Splice` columns are the backfill series of `config.SPLICES`; the code switches to the main
index at the dates given there. Before 1999, the official MSCI gross total return indices
(GDDUEAFE, GDUEEGF) are observed only about 69 days a year. The two constructed series combine
the daily MSCI price indices (MXEA, MXEF) with a dividend factor that is spread evenly over the
trading days of each month, so that their monthly returns equal those of the gross total return
indices (thesis, Appendix C). See `design_choices.md`, Sections 1–2.

`0_Data/00_data.ipynb` turns this file into `data/processed/` (returns, excess returns,
risk-free rate and asset categories). Every later step reads `data/processed/`.
