# main.py (CLI)
from __future__ import annotations

import argparse
from predictor import run_pipeline

def parse_args():
    p = argparse.ArgumentParser(description="LSTM stock predictor (next-day Close).")
    p.add_argument("--symbol", type=str, default="005930.KS")
    p.add_argument("--period", type=str, default="1y")
    p.add_argument("--window", type=int, default=20)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--test_ratio", type=float, default=0.2)
    p.add_argument("--no_news", action="store_true", help="Disable news sentiment")
    p.add_argument("--news_query", type=str, default="")
    p.add_argument("--news_lookback", type=int, default=7)
    p.add_argument("--news_lang", type=str, default="en")
    p.add_argument("--verbose", type=int, default=0)
    return p.parse_args()

def main():
    args = parse_args()
    _, metrics = run_pipeline(
        symbol=args.symbol,
        period=args.period,
        window=args.window,
        epochs=args.epochs,
        batch=args.batch,
        test_ratio=args.test_ratio,
        use_news=not args.no_news,
        news_query=args.news_query,
        news_lookback=args.news_lookback,
        news_lang=args.news_lang,
        verbose=args.verbose,
    )

    print(f"[{metrics['symbol']}] USDKRW={metrics['usdkrw']:.2f}")
    print(f"Test MAE : {metrics['test_mae']:.4f}")
    print(f"Test RMSE: {metrics['test_rmse']:.4f}")
    print(f"Last Close           : {metrics['last_close']:.2f}")
    print(f"Predicted Next Close : {metrics['pred_next_close']:.2f}")
    print(f"Plot saved -> {metrics['plot_path']}")

if __name__ == "__main__":
    main()
