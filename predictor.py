# predictor.py
from __future__ import annotations

import numpy as np
import pandas as pd

from data_collector import get_stock_data, get_exchange_rate_usdkrw
from technical_indicators import add_technical_indicators
from news_collector import build_daily_sentiment_series
from model import train_model, predict_next_close, predict_series
from utils import train_test_split_time_series, mae, rmse
from plotter import save_prediction_plot

def run_pipeline(
    symbol: str = "005930.KS",
    period: str = "1y",
    window: int = 20,
    epochs: int = 30,
    batch: int = 32,
    test_ratio: float = 0.2,
    use_news: bool = True,
    news_query: str = "",
    news_lookback: int = 7,
    news_lang: str = "en",
    verbose: int = 0,
    out_plot: str = "output/prediction_plot.png",
):
    df = get_stock_data(symbol, period=period)
    if df.empty:
        raise ValueError("No data returned from yfinance. Check symbol/period.")
    df.index = pd.DatetimeIndex(df.index)

    df = add_technical_indicators(df)

    usdkrw = get_exchange_rate_usdkrw()
    df["USDKRW"] = float(usdkrw)

    if use_news:
        q = news_query.strip() or symbol
        df["Sentiment"] = build_daily_sentiment_series(pd.DatetimeIndex(df.index), query=q, lookback_days=news_lookback, language=news_lang)
    else:
        df["Sentiment"] = 0.0

    df["TargetNextClose"] = df["Close"].shift(-1)
    df.dropna(inplace=True)

    features = ["Close", "Volume", "MA20", "RSI14", "RET1", "VOL20", "Sentiment", "USDKRW"]
    X = df[features].to_numpy(dtype=np.float32)
    y = df["TargetNextClose"].to_numpy(dtype=np.float32)

    train_idx, test_idx = train_test_split_time_series(len(df), test_ratio=test_ratio)
    X_train, y_train = X[train_idx], y[train_idx]

    if len(X_train) <= window + 5:
        raise ValueError("Not enough training data for the chosen window. Use a longer period or smaller window.")

    trained = train_model(X_train, y_train, window=window, epochs=epochs, batch_size=batch, verbose=verbose)

    start = max(0, int(test_idx[0]) - window)
    X_for_pred = X[start:]
    preds_all = predict_series(trained, X_for_pred, window=window)
    pred_index = df.index[start:]
    df["PredNextClose"] = pd.Series(preds_all, index=pred_index, name="PredNextClose")

    test_true = df.loc[df.index[test_idx], "TargetNextClose"].to_numpy(dtype=float)
    test_pred = df.loc[df.index[test_idx], "PredNextClose"].to_numpy(dtype=float)

    metrics = {
        "symbol": symbol,
        "usdkrw": float(usdkrw),
        "test_mae": mae(test_true, test_pred),
        "test_rmse": rmse(test_true, test_pred),
        "last_close": float(df["Close"].iloc[-1]),
        "pred_next_close": float(predict_next_close(trained, df[features].iloc[-window:].to_numpy(dtype=np.float32))),
    }

    save_prediction_plot(df.dropna(subset=["PredNextClose"]), y_col="TargetNextClose", pred_col="PredNextClose", out_path=out_plot)
    metrics["plot_path"] = out_plot

    return df, metrics
