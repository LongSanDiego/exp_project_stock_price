# Stock Price Prediction

A machine learning project that combines historical stock data with internet-sourced sentiment data to predict stock prices.

## Project Goal

Build a predictive model for stock prices by integrating:
- Historical price and volume data (Yahoo Finance)
- Technical indicators (RSI, MACD, Bollinger Bands, etc.)
- News sentiment analysis (FinBERT)

## Tech Stack

| Category | Library |
|---|---|
| Stock Data | `yfinance` |
| Data Processing | `pandas`, `numpy` |
| Technical Indicators | `ta` |
| Sentiment Analysis | `transformers` (FinBERT) |
| ML Models | `scikit-learn`, `xgboost` |
| Deep Learning | `torch` (LSTM) |
| Visualization | `matplotlib`, `plotly` |
| Notebooks | `jupyter` |

## Project Structure

```
exp_project_stock_price/
├── data/
│   ├── raw/               # Raw downloaded stock and news data
│   └── processed/         # Cleaned and feature-engineered data
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_sentiment_analysis.ipynb
│   └── 04_model_training.ipynb
├── src/
│   ├── data_collection.py # Fetch stock + news data
│   ├── features.py        # Technical indicators + sentiment features
│   ├── model.py           # Model training and evaluation
│   └── predict.py         # Inference
├── requirements.txt
└── README.md
```

## Setup

### 1. Install dependencies

```bash
pip3 install yfinance pandas numpy scikit-learn xgboost ta transformers torch matplotlib plotly jupyter
```

### 2. Launch Jupyter

```bash
jupyter lab
```

## Workflow

1. **Data Collection** — Download OHLCV data via `yfinance`, fetch financial news
2. **Feature Engineering** — Compute technical indicators using `ta`
3. **Sentiment Analysis** — Score news headlines with FinBERT
4. **Model Training** — Train XGBoost and/or LSTM models
5. **Evaluation** — Backtest predictions against held-out data

## Models

- **Baseline**: XGBoost on technical features
- **Advanced**: LSTM with combined price + sentiment features

## Environment

- Python 3.12
- macOS (Apple Silicon)
