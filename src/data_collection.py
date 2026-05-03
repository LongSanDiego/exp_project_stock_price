"""
Data collection: NVIDIA (NVDA) stock price + news headlines
"""

import yfinance as yf
import pandas as pd
import requests
from datetime import datetime, timedelta
from pathlib import Path

TICKER = "NVDA"
DATA_DIR = Path(__file__).parent.parent / "data"


def fetch_stock_data(ticker: str = TICKER, period: str = "2y") -> pd.DataFrame:
    """Download OHLCV data from Yahoo Finance."""
    print(f"Fetching stock data for {ticker}...")
    df = yf.download(ticker, period=period, auto_adjust=True)
    df.columns = [c.lower() for c in df.columns]
    df.index.name = "date"
    output_path = DATA_DIR / "raw" / f"{ticker.lower()}_ohlcv.csv"
    df.to_csv(output_path)
    print(f"Saved {len(df)} rows to {output_path}")
    return df


def fetch_news_headlines(ticker: str = TICKER, api_key: str = None) -> pd.DataFrame:
    """
    Fetch news headlines from NewsAPI.
    Requires a free API key from https://newsapi.org

    If no API key is provided, returns sample headlines for testing.
    """
    if api_key is None:
        print("No NewsAPI key provided — using sample data.")
        return _sample_headlines(ticker)

    query = f"{ticker} NVIDIA stock"
    url = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": 100,
        "from": (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d"),
        "apiKey": api_key,
    }
    response = requests.get(url, params=params)
    response.raise_for_status()

    articles = response.json().get("articles", [])
    records = [
        {
            "date": a["publishedAt"][:10],
            "headline": a["title"],
            "source": a["source"]["name"],
        }
        for a in articles
        if a.get("title")
    ]
    df = pd.DataFrame(records)
    output_path = DATA_DIR / "raw" / f"{ticker.lower()}_news.csv"
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} headlines to {output_path}")
    return df


def _sample_headlines(ticker: str) -> pd.DataFrame:
    """Sample headlines for testing without an API key."""
    today = datetime.now().date()
    records = [
        {"date": str(today - timedelta(days=i)), "headline": h, "source": "Sample"}
        for i, h in enumerate([
            "NVIDIA reports record revenue driven by AI chip demand",
            "NVDA stock surges after blowout earnings beat expectations",
            "Jensen Huang unveils next-generation Blackwell GPU architecture",
            "NVIDIA faces supply constraints amid soaring AI infrastructure demand",
            "Analysts raise NVDA price targets following strong data center growth",
            "NVIDIA expands partnerships with major cloud providers",
            "NVDA pulls back as investors take profits after rally",
            "NVIDIA stock falls on broader tech sector selloff",
            "Competition concerns weigh on NVDA as AMD launches new AI chips",
            "NVIDIA dominates AI chip market with over 80% share",
        ])
    ]
    return pd.DataFrame(records)


if __name__ == "__main__":
    fetch_stock_data()
    fetch_news_headlines()
