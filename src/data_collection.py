"""
Data collection: NVIDIA (NVDA) stock price, fundamentals, sentiment, and more
"""

import yfinance as yf
import pandas as pd
import requests
import json
from datetime import datetime, timedelta
from pathlib import Path

TICKER = "NVDA"
DATA_DIR = Path(__file__).parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"


def _save_csv(df: pd.DataFrame, filename: str):
    path = RAW_DIR / filename
    df.to_csv(path)
    print(f"  Saved {filename} ({len(df)} rows)")


def _save_json(data: dict, filename: str):
    path = RAW_DIR / filename
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"  Saved {filename}")


def fetch_stock_data(ticker: str = TICKER) -> pd.DataFrame:
    """Download last 2 years of OHLCV data from Yahoo Finance."""
    end = datetime.now()
    start = end - timedelta(days=2 * 365)
    print(f"Fetching stock data for {ticker} from {start.date()} to {end.date()}...")
    df = yf.download(ticker, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"), auto_adjust=True)
    # Flatten multi-level columns that yfinance may produce
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0].lower() for col in df.columns]
    else:
        df.columns = [c.lower() for c in df.columns]
    df.index.name = "date"
    output_path = RAW_DIR / f"{ticker.lower()}_ohlcv.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=True, header=True)
    print(f"  Saved nvda_ohlcv.csv ({len(df)} rows)")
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
    _save_csv(df, f"{ticker.lower()}_news.csv")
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
    df = pd.DataFrame(records)
    _save_csv(df, f"{ticker.lower()}_news.csv")
    return df


def fetch_fundamentals(ticker: str = TICKER):
    """Fetch company info, financials, balance sheet, cash flow."""
    stock = yf.Ticker(ticker)
    print(f"\nFetching fundamentals for {ticker}...")

    # Company info — key fields as JSON
    info = stock.info
    key_fields = [
        "shortName", "sector", "industry", "marketCap", "enterpriseValue",
        "trailingPE", "forwardPE", "priceToBook", "priceToSalesTrailingTwelveMonths",
        "trailingEps", "forwardEps", "beta", "shortRatio", "52WeekChange",
        "revenueGrowth", "earningsGrowth", "grossMargins", "operatingMargins",
        "profitMargins", "returnOnEquity", "returnOnAssets", "debtToEquity",
        "currentRatio", "quickRatio", "freeCashflow", "dividendYield",
        "sharesOutstanding", "floatShares", "sharesShort", "shortPercentOfFloat",
    ]
    filtered_info = {k: info.get(k) for k in key_fields}
    _save_json(filtered_info, f"{ticker.lower()}_info.json")

    # Financials — CSV (best for tabular comparison over time)
    for name, attr in [
        ("income_annual", stock.financials),
        ("income_quarterly", stock.quarterly_financials),
        ("balance_sheet_annual", stock.balance_sheet),
        ("balance_sheet_quarterly", stock.quarterly_balance_sheet),
        ("cashflow_annual", stock.cashflow),
        ("cashflow_quarterly", stock.quarterly_cashflow),
    ]:
        try:
            df = attr.T  # transpose: rows=periods, cols=metrics
            df.index.name = "period"
            _save_csv(df, f"{ticker.lower()}_{name}.csv")
        except Exception as e:
            print(f"  Skipped {name}: {e}")


def fetch_estimates(ticker: str = TICKER):
    """Fetch analyst estimates, recommendations, upgrades/downgrades."""
    stock = yf.Ticker(ticker)
    print(f"\nFetching analyst estimates for {ticker}...")

    for name, attr in [
        ("earnings_dates", stock.earnings_dates),
        ("recommendations", stock.recommendations),
        ("upgrades_downgrades", stock.upgrades_downgrades),
        ("analyst_price_targets", stock.analyst_price_targets),
        ("eps_trend", stock.eps_trend),
        ("revenue_estimate", stock.revenue_estimate),
    ]:
        try:
            if attr is None or (hasattr(attr, 'empty') and attr.empty):
                print(f"  Skipped {name}: no data")
                continue
            df = attr if isinstance(attr, pd.DataFrame) else pd.DataFrame(attr)
            df.index.name = "date"
            _save_csv(df, f"{ticker.lower()}_{name}.csv")
        except Exception as e:
            print(f"  Skipped {name}: {e}")


def fetch_ownership(ticker: str = TICKER):
    """Fetch institutional holders, insider transactions."""
    stock = yf.Ticker(ticker)
    print(f"\nFetching ownership data for {ticker}...")

    for name, attr in [
        ("major_holders", stock.major_holders),
        ("institutional_holders", stock.institutional_holders),
        ("mutualfund_holders", stock.mutualfund_holders),
        ("insider_transactions", stock.insider_transactions),
        ("insider_purchases", stock.insider_purchases),
    ]:
        try:
            if attr is None or (hasattr(attr, 'empty') and attr.empty):
                print(f"  Skipped {name}: no data")
                continue
            df = attr if isinstance(attr, pd.DataFrame) else pd.DataFrame(attr)
            _save_csv(df, f"{ticker.lower()}_{name}.csv")
        except Exception as e:
            print(f"  Skipped {name}: {e}")


def fetch_events(ticker: str = TICKER):
    """Fetch dividends, splits, calendar events."""
    stock = yf.Ticker(ticker)
    print(f"\nFetching events for {ticker}...")

    for name, attr in [
        ("dividends", stock.dividends),
        ("splits", stock.splits),
    ]:
        try:
            df = attr.to_frame() if isinstance(attr, pd.Series) else attr
            df.index.name = "date"
            _save_csv(df, f"{ticker.lower()}_{name}.csv")
        except Exception as e:
            print(f"  Skipped {name}: {e}")

    try:
        calendar = stock.calendar
        if calendar:
            _save_json(calendar, f"{ticker.lower()}_calendar.json")
    except Exception as e:
        print(f"  Skipped calendar: {e}")


def fetch_builtin_news(ticker: str = TICKER):
    """Fetch built-in news articles from yfinance (no API key needed)."""
    stock = yf.Ticker(ticker)
    print(f"\nFetching built-in news for {ticker}...")

    try:
        articles = stock.news
        records = []
        for a in articles:
            content = a.get("content", {})
            records.append({
                "date": content.get("pubDate", "")[:10],
                "title": content.get("title", ""),
                "summary": content.get("summary", ""),
                "provider": content.get("provider", {}).get("displayName", ""),
                "url": content.get("canonicalUrl", {}).get("url", ""),
            })
        df = pd.DataFrame(records)
        _save_csv(df, f"{ticker.lower()}_yf_news.csv")
    except Exception as e:
        print(f"  Skipped built-in news: {e}")


def fetch_options(ticker: str = TICKER):
    """Fetch options chain for nearest expiry — put/call volume as sentiment signal."""
    stock = yf.Ticker(ticker)
    print(f"\nFetching options for {ticker}...")

    try:
        expiries = stock.options
        if not expiries:
            print("  No options data available.")
            return
        # Use nearest expiry
        nearest = expiries[0]
        chain = stock.option_chain(nearest)

        calls = chain.calls.copy()
        calls["type"] = "call"
        puts = chain.puts.copy()
        puts["type"] = "put"

        df = pd.concat([calls, puts], ignore_index=True)
        _save_csv(df, f"{ticker.lower()}_options_{nearest}.csv")
        print(f"  Expiry used: {nearest}")
    except Exception as e:
        print(f"  Skipped options: {e}")


def fetch_all(ticker: str = TICKER):
    """Run all fetchers and save everything to data/raw/."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{'='*50}")
    print(f"Collecting all data for {ticker}")
    print(f"{'='*50}")

    fetch_stock_data(ticker)
    fetch_news_headlines(ticker)
    fetch_builtin_news(ticker)
    fetch_fundamentals(ticker)
    fetch_estimates(ticker)
    fetch_ownership(ticker)
    fetch_events(ticker)
    fetch_options(ticker)

    print(f"\n{'='*50}")
    print("Done! Files saved to data/raw/:")
    for f in sorted(RAW_DIR.iterdir()):
        size = f.stat().st_size / 1024
        print(f"  {f.name:<45} {size:>6.1f} KB")
    print(f"{'='*50}")


if __name__ == "__main__":
    fetch_all()
