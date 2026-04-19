# news_collector.py
from __future__ import annotations

import requests
import pandas as pd
from datetime import datetime, timedelta, timezone
from typing import Union

from config import NEWS_API_KEY, DEFAULT_SENTIMENT
from sentiment_analyzer import analyze_sentiment

def _newsapi_everything(query: str, from_dt: datetime, to_dt: datetime, language: str = "en", page_size: int = 50):
    if not NEWS_API_KEY:
        return []

    url = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "from": from_dt.strftime("%Y-%m-%d"),
        "to": to_dt.strftime("%Y-%m-%d"),
        "language": language,
        "sortBy": "publishedAt",
        "pageSize": page_size,
    }
    headers = {"X-Api-Key": NEWS_API_KEY}

    try:
        r = requests.get(url, params=params, headers=headers, timeout=15)
        data = r.json()
        return data.get("articles", []) if data.get("status") == "ok" else []
    except Exception:
        return []

def build_daily_sentiment_series(
    dates: Union[pd.DatetimeIndex, pd.Index],
    query: str,
    lookback_days: int = 7,
    language: str = "en",
) -> pd.Series:
    dt_index = pd.DatetimeIndex(dates)

    if not NEWS_API_KEY:
        return pd.Series([float(DEFAULT_SENTIMENT)] * len(dt_index), index=dt_index, name="Sentiment")

    sentiments = []
    for d in dt_index:
        to_dt = datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
        from_dt = to_dt - timedelta(days=lookback_days)

        articles = _newsapi_everything(query=query, from_dt=from_dt, to_dt=to_dt, language=language)
        if not articles:
            sentiments.append(float(DEFAULT_SENTIMENT))
            continue

        scores = []
        for a in articles[:30]:
            text = " ".join([a.get("title") or "", a.get("description") or ""]).strip()
            if text:
                scores.append(analyze_sentiment(text))
        sentiments.append(float(sum(scores) / len(scores)) if scores else float(DEFAULT_SENTIMENT))

    return pd.Series(sentiments, index=dt_index, name="Sentiment")
