# sentiment_analyzer.py
from __future__ import annotations

from functools import lru_cache
from typing import Any, cast
from transformers import pipeline

@lru_cache(maxsize=1)
def _get_pipeline() -> Any:
    return cast(Any, pipeline("sentiment-analysis", model="ProsusAI/finbert"))

def analyze_sentiment(text: str) -> float:
    """Return sentiment score in [-1, 1]."""
    try:
        pipe = _get_pipeline()
        result = pipe(text[:1500])
        label = str(result[0].get("label", "")).lower()
        score = float(result[0].get("score", 0.0))
        if "positive" in label:
            return score
        if "negative" in label:
            return -score
        return 0.0
    except Exception:
        return 0.0
