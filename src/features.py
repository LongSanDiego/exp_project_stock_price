"""
Feature engineering: technical indicators + FinBERT sentiment scores
"""

import pandas as pd
import numpy as np
from pathlib import Path
from ta.trend import MACD, EMAIndicator, SMAIndicator
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import OnBalanceVolumeIndicator
from transformers import pipeline

TICKER = "NVDA"
DATA_DIR = Path(__file__).parent.parent / "data"


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add technical analysis features to OHLCV dataframe."""
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Trend
    df["ema_9"] = EMAIndicator(close, window=9).ema_indicator()
    df["ema_21"] = EMAIndicator(close, window=21).ema_indicator()
    df["sma_50"] = SMAIndicator(close, window=50).sma_indicator()
    df["sma_200"] = SMAIndicator(close, window=200).sma_indicator()

    macd = MACD(close)
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_diff"] = macd.macd_diff()

    # Momentum
    df["rsi_14"] = RSIIndicator(close, window=14).rsi()
    stoch = StochasticOscillator(high, low, close)
    df["stoch_k"] = stoch.stoch()
    df["stoch_d"] = stoch.stoch_signal()

    # Volatility
    bb = BollingerBands(close)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_width"] = bb.bollinger_wband()
    df["atr_14"] = AverageTrueRange(high, low, close).average_true_range()

    # Volume
    df["obv"] = OnBalanceVolumeIndicator(close, volume).on_balance_volume()

    # Price-based
    df["returns_1d"] = close.pct_change(1)
    df["returns_5d"] = close.pct_change(5)
    df["log_return"] = np.log(close / close.shift(1))

    # Target: next-day return (positive = price goes up)
    df["target"] = (close.shift(-1) > close).astype(int)

    df.dropna(inplace=True)
    return df


def compute_sentiment_scores(news_df: pd.DataFrame) -> pd.DataFrame:
    """Score news headlines with FinBERT and aggregate by date."""
    print("Loading FinBERT model (first run will download ~400MB)...")
    sentiment_pipeline = pipeline(
        "text-classification",
        model="ProsusAI/finbert",
        truncation=True,
        max_length=512,
    )

    label_map = {"positive": 1.0, "negative": -1.0, "neutral": 0.0}

    scores = []
    for headline in news_df["headline"].tolist():
        result = sentiment_pipeline(headline)[0]
        score = label_map.get(result["label"].lower(), 0.0) * result["score"]
        scores.append(score)

    news_df = news_df.copy()
    news_df["sentiment_score"] = scores

    # Aggregate daily average sentiment
    daily_sentiment = (
        news_df.groupby("date")["sentiment_score"]
        .mean()
        .reset_index()
        .rename(columns={"sentiment_score": "sentiment"})
    )
    daily_sentiment["date"] = pd.to_datetime(daily_sentiment["date"])
    daily_sentiment.set_index("date", inplace=True)
    return daily_sentiment


def build_feature_matrix(ticker: str = TICKER) -> pd.DataFrame:
    """Merge technical indicators with sentiment scores."""
    price_path = DATA_DIR / "raw" / f"{ticker.lower()}_ohlcv.csv"
    news_path = DATA_DIR / "raw" / f"{ticker.lower()}_news.csv"

    price_df = pd.read_csv(price_path, index_col="date", parse_dates=True)
    price_df = add_technical_indicators(price_df)

    if news_path.exists():
        news_df = pd.read_csv(news_path)
        sentiment_df = compute_sentiment_scores(news_df)
        df = price_df.join(sentiment_df, how="left")
        df["sentiment"] = df["sentiment"].fillna(0.0)
    else:
        df = price_df
        df["sentiment"] = 0.0

    output_path = DATA_DIR / "processed" / f"{ticker.lower()}_features.csv"
    df.to_csv(output_path)
    print(f"Feature matrix saved to {output_path} — shape: {df.shape}")
    return df


if __name__ == "__main__":
    build_feature_matrix()
