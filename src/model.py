"""
Model training: XGBoost classifier + LSTM for NVDA price direction prediction
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import xgboost as xgb
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

TICKER = "NVDA"
DATA_DIR = Path(__file__).parent.parent / "data"

FEATURE_COLS = [
    "ema_9", "ema_21", "sma_50", "macd", "macd_signal", "macd_diff",
    "rsi_14", "stoch_k", "stoch_d", "bb_width", "atr_14", "obv",
    "returns_1d", "returns_5d", "log_return", "sentiment",
]


# ─── XGBoost ──────────────────────────────────────────────────────────────────

def train_xgboost(df: pd.DataFrame):
    """Train XGBoost classifier with time-series cross-validation."""
    X = df[FEATURE_COLS].values
    y = df["target"].values

    tscv = TimeSeriesSplit(n_splits=5)
    scores = []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        preds = model.predict(X_val)
        acc = accuracy_score(y_val, preds)
        scores.append(acc)
        print(f"Fold {fold+1} accuracy: {acc:.4f}")

    print(f"\nMean CV accuracy: {np.mean(scores):.4f} (+/- {np.std(scores):.4f})")

    # Final model on all data
    final_model = xgb.XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        use_label_encoder=False, eval_metric="logloss", random_state=42,
    )
    final_model.fit(X, y)
    return final_model


# ─── LSTM ─────────────────────────────────────────────────────────────────────

class LSTMModel(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return torch.sigmoid(self.fc(out[:, -1, :]))


def make_sequences(X: np.ndarray, y: np.ndarray, seq_len: int = 20):
    """Convert flat features into sequences for LSTM input."""
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i - seq_len:i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)


def train_lstm(df: pd.DataFrame, seq_len: int = 20, epochs: int = 30):
    """Train LSTM model on sequential features."""
    scaler = StandardScaler()
    X = scaler.fit_transform(df[FEATURE_COLS].values)
    y = df["target"].values.astype(np.float32)

    X_seq, y_seq = make_sequences(X, y, seq_len)

    split = int(len(X_seq) * 0.8)
    X_train, X_val = X_seq[:split], X_seq[split:]
    y_train, y_val = y_seq[:split], y_seq[split:]

    train_ds = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    val_ds = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val))
    train_dl = DataLoader(train_ds, batch_size=32, shuffle=False)
    val_dl = DataLoader(val_ds, batch_size=32)

    model = LSTMModel(input_size=len(FEATURE_COLS))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCELoss()

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_dl:
            optimizer.zero_grad()
            loss = criterion(model(xb).squeeze(), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for xb, yb in val_dl:
                out = model(xb).squeeze()
                preds.extend((out > 0.5).int().tolist())
                targets.extend(yb.int().tolist())

        acc = accuracy_score(targets, preds)
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs} — val accuracy: {acc:.4f}")

    print("\nClassification Report:")
    print(classification_report(targets, preds, target_names=["Down", "Up"]))
    return model, scaler


if __name__ == "__main__":
    feature_path = DATA_DIR / "processed" / f"{TICKER.lower()}_features.csv"
    df = pd.read_csv(feature_path, index_col="date", parse_dates=True)

    print("=== XGBoost ===")
    xgb_model = train_xgboost(df)

    print("\n=== LSTM ===")
    lstm_model, scaler = train_lstm(df)
