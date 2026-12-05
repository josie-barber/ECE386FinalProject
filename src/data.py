# Download and cache the raw data: US macro series from FRED and monthly
# sector ETF prices from Yahoo Finance.
# AI attribution: initial version generated with Claude, reviewed by Josie.

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# FRED series id -> transform used to make it stationary (see features.py)
FRED_SERIES = {
    "CPIAUCSL": "logdiff",  # CPI
    "PAYEMS": "logdiff",    # nonfarm payrolls
    "INDPRO": "logdiff",    # industrial production
    "M2SL": "logdiff",      # M2 money supply
    "UNRATE": "diff",       # unemployment rate
    "FEDFUNDS": "diff",     # fed funds rate
    "GS10": "diff",         # 10y treasury yield
    "TB3MS": "diff",        # 3m t-bill yield
    "UMCSENT": "diff",      # UMich consumer sentiment
    "BAA": "diff",          # Moody's Baa corporate yield
}

# The 9 original SPDR sector ETFs (all trade since Dec 1998), plus SPY as a benchmark
SECTOR_ETFS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
BENCHMARK = "SPY"


def download_fred(series_ids=FRED_SERIES, start="1980-01-01"):
    frames = []
    for sid in series_ids:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        s = pd.read_csv(url, index_col=0, parse_dates=True, na_values=".")
        frames.append(s.rename(columns={s.columns[0]: sid}))
    macro = pd.concat(frames, axis=1).loc[start:]
    macro.index.name = "date"
    return macro


def download_etfs(tickers=SECTOR_ETFS + [BENCHMARK], start="1998-12-01"):
    import yfinance as yf

    prices = yf.download(tickers, start=start, interval="1mo", auto_adjust=True)["Close"]
    prices.index.name = "date"
    # drop the current month, since it isn't finished yet
    this_month = pd.Timestamp.today().to_period("M").to_timestamp()
    return prices[prices.index < this_month].dropna(how="all")


def download_all():
    DATA_DIR.mkdir(exist_ok=True)
    download_fred().to_csv(DATA_DIR / "macro_raw.csv")
    download_etfs().to_csv(DATA_DIR / "etf_prices.csv")


def load():
    macro = pd.read_csv(DATA_DIR / "macro_raw.csv", index_col=0, parse_dates=True)
    prices = pd.read_csv(DATA_DIR / "etf_prices.csv", index_col=0, parse_dates=True)
    return macro, prices
