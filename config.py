# config.py
import os
from dotenv import load_dotenv

load_dotenv()

NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")
ALPHA_VANTAGE_KEY = os.getenv("ALPHA_VANTAGE_KEY", "")

DEFAULT_USDKRW = float(os.getenv("DEFAULT_USDKRW", "1320"))
DEFAULT_SENTIMENT = float(os.getenv("DEFAULT_SENTIMENT", "0"))
