# data_collector.py
from __future__ import annotations

import requests
import yfinance as yf
import pandas as pd
from config import ALPHA_VANTAGE_KEY, DEFAULT_USDKRW

def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [c[0] if isinstance(c, tuple) and len(c) > 0 else str(c) for c in df.columns]
    else:
        df = df.copy()
        df.columns = [str(c) for c in df.columns]

    rename_map = {
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "adj close": "Adj Close",
        "adjclose": "Adj Close",
        "volume": "Volume",
    }
    df = df.rename(columns={c: rename_map.get(c.strip().lower(), c) for c in df.columns})
    return df

def get_stock_data(symbol: str = "005930.KS", period: str = "1y") -> pd.DataFrame:
    df = yf.download(symbol, period=period, auto_adjust=False, progress=False)
    df = _normalize_columns(df)
    return df

def get_exchange_rate_usdkrw() -> float:
    if not ALPHA_VANTAGE_KEY:
        return float(DEFAULT_USDKRW)

    url = (
        "https://www.alphavantage.co/query"
        f"?function=CURRENCY_EXCHANGE_RATE&from_currency=USD&to_currency=KRW&apikey={ALPHA_VANTAGE_KEY}"
    )
    try:
        r = requests.get(url, timeout=10)
        data = r.json()
        rate = data["Realtime Currency Exchange Rate"]["5. Exchange Rate"]
        return float(rate)
    except Exception:
        return float(DEFAULT_USDKRW)
