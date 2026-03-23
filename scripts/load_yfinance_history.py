"""
Load 5+ years of daily data from yfinance (free, no API key needed).
yfinance supports full historical daily data for NSE/BSE equities.

Usage:
    python -m scripts.load_yfinance_history
"""

import sys
import os
import time

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.logging_config import setup_logging
from data.storage.database import init_db, upsert_prices
from data.ingestion.fetcher import fetch_yfinance

setup_logging("INFO")

# Equities: yfinance supports full history
# MCX: yfinance doesn't have MCX futures, skip them
TICKERS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
]

YEARS = 5
DAYS = YEARS * 365


def main():
    init_db()
    total = 0

    print(f"\nLoading {YEARS} years of daily data for {len(TICKERS)} tickers via yfinance")
    print("=" * 60)

    for ticker in TICKERS:
        print(f"\n{'='*60}")
        print(f"  {ticker} - fetching {YEARS} years daily...")

        df = fetch_yfinance(ticker, interval="1d", days=DAYS)
        if df.empty:
            print(f"  No data for {ticker}")
            continue

        print(f"  Got {len(df)} candles: {df['datetime'].min().date()} to {df['datetime'].max().date()}")
        inserted = upsert_prices(df, ticker=ticker, interval="1d")
        print(f"  Stored {inserted} new rows")
        total += len(df)
        time.sleep(1)

    print(f"\n{'='*60}")
    print(f"DONE - {total} total candles loaded")
    print("=" * 60)


if __name__ == "__main__":
    main()
