# Stock Predictor GUI (LSTM + Technicals + News Sentiment)

## Install
```bash
pip install -r requirements.txt
```

## API keys (optional)
Copy `.env.example` to `.env` and fill keys:
```bash
copy .env.example .env
```

## Run (GUI)
```bash
python app.py
```

## Run (CLI)
```bash
python main.py --symbol 005930.KS --period 1y --window 20 --epochs 30 --news_query "Samsung Electronics"
```

Notes:
- First run can be slow because Transformers (FinBERT) downloads the model.
- If you don't want news sentiment, uncheck it in the GUI or use `--no_news` in CLI.
