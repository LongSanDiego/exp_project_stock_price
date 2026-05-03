"""
Inference: predict next-day price direction for NVDA
"""

import pandas as pd
import numpy as np
from pathlib import Path
from data_collection import fetch_stock_data, fetch_news_headlines
from features import build_feature_matrix
from model import FEATURE_COLS, LSTMModel

TICKER = "NVDA"
DATA_DIR = Path(__file__).parent.parent / "data"


def predict_next_day(use_lstm: bool = False, model=None, scaler=None) -> dict:
    """
    Refresh data, build features, and predict tomorrow's price direction.
    Returns a dict with the prediction and latest indicators.
    """
    # Refresh data
    fetch_stock_data(TICKER)
    fetch_news_headlines(TICKER)
    df = build_feature_matrix(TICKER)

    latest = df.iloc[-1]
    features = latest[FEATURE_COLS].values.reshape(1, -1)

    if use_lstm and model is not None and scaler is not None:
        import torch
        seq_len = 20
        X = scaler.transform(df[FEATURE_COLS].values)
        seq = torch.FloatTensor(X[-seq_len:]).unsqueeze(0)
        model.eval()
        with torch.no_grad():
            prob = model(seq).item()
        direction = "UP" if prob > 0.5 else "DOWN"
        confidence = prob if prob > 0.5 else 1 - prob
    else:
        # XGBoost path — model.predict_proba expected
        prob = model.predict_proba(features)[0][1]
        direction = "UP" if prob > 0.5 else "DOWN"
        confidence = prob if prob > 0.5 else 1 - prob

    result = {
        "ticker": TICKER,
        "date": str(df.index[-1].date()),
        "close": round(latest["close"], 2),
        "rsi_14": round(latest["rsi_14"], 2),
        "macd": round(latest["macd"], 4),
        "sentiment": round(latest["sentiment"], 4),
        "prediction": direction,
        "confidence": round(confidence * 100, 1),
    }

    print(f"\n{'='*40}")
    print(f"NVDA Next-Day Prediction")
    print(f"{'='*40}")
    for k, v in result.items():
        print(f"  {k:<14}: {v}")
    print(f"{'='*40}\n")

    return result


if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.dirname(__file__))

    from model import train_xgboost
    feature_path = DATA_DIR / "processed" / f"{TICKER.lower()}_features.csv"
    df = pd.read_csv(feature_path, index_col="date", parse_dates=True)
    xgb_model = train_xgboost(df)

    predict_next_day(use_lstm=False, model=xgb_model)
