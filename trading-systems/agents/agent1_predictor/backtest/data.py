"""
data.py  —  Historical candle loading for backtests
===================================================
yfinance (downloaded once, cached as CSV under backtest/cache/) or a local CSV
with columns timestamp, open, high, low, close, volume.

yfinance limits: 15m bars reach back ~60 days, 1h ~730 days, 1d many years.
For longer intraday history, export candles (e.g. from Fyers) to CSV and use
load_csv().
"""

import os

import pandas as pd

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
COLUMNS = ["open", "high", "low", "close", "volume"]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=str.lower)
    df = df[COLUMNS].apply(pd.to_numeric, errors="coerce").dropna()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index.name = "timestamp"
    return df


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="timestamp", parse_dates=True)
    return _clean(df)


def load_history(symbol: str, interval: str = "1h", period: str = "730d", refresh: bool = False) -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)
    safe = symbol.replace(":", "_").replace("/", "_")
    path = os.path.join(CACHE_DIR, f"{safe}_{interval}_{period}.csv")
    if os.path.exists(path) and not refresh:
        return load_csv(path)

    import yfinance as yf   # imported lazily so offline tests need no network stack

    df = yf.download(symbol, interval=interval, period=period, progress=False, auto_adjust=True)
    if df is None or df.empty:
        raise RuntimeError(f"No data returned for {symbol} ({interval}, {period})")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = _clean(df)
    df.to_csv(path)
    return df
