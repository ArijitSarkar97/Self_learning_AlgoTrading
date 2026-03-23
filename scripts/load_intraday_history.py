"""
Load intraday (5m and 15m) historical data from yfinance + Fyers.

yfinance limits:
  - 5m:  max 60 days
  - 15m: max 60 days

Fyers limits (if authenticated):
  - 5m:  ~90 days per chunk
  - 15m: ~90 days per chunk

This script tries Fyers first (more data), then yfinance as fallback.

Usage:
    python -m scripts.load_intraday_history
"""

import sys
import os
import time

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.logging_config import setup_logging
from data.storage.database import init_db, upsert_prices, get_prices
from data.ingestion.fetcher import fetch_yfinance

setup_logging("INFO")

TICKERS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
]

# yfinance max days for intraday
INTERVALS = {
    "5m":  60,   # max 60 days
    "15m": 60,   # max 60 days
}


def try_fyers(ticker, interval, days):
    """Try Fyers API for more intraday history."""
    try:
        from data.ingestion.fyers_fetcher import fetch_historical
        df = fetch_historical(ticker, interval=interval, days=days)
        if not df.empty:
            return df
    except Exception as e:
        print(f"    Fyers failed: {e}")
    return None


def main():
    init_db()
    total = 0
    grand_new = 0

    print(f"\nLoading intraday data for {len(TICKERS)} tickers")
    print(f"Intervals: {list(INTERVALS.keys())}")
    print("=" * 70)

    for ticker in TICKERS:
        print(f"\n{'=' * 70}")
        print(f"  {ticker}")
        print(f"{'=' * 70}")

        for interval, yf_max_days in INTERVALS.items():
            # Check existing data
            existing = get_prices(ticker, interval)
            existing_count = len(existing)
            if existing_count > 0:
                print(f"\n  [{interval}] Existing: {existing_count} bars "
                      f"({existing['datetime'].min()} to {existing['datetime'].max()})")
            else:
                print(f"\n  [{interval}] No existing data")

            # Try Fyers first (supports more days: ~90 days for intraday)
            df = None
            source = ""

            fyers_days = 90  # Fyers supports ~90 days for intraday
            print(f"  [{interval}] Trying Fyers ({fyers_days} days)...")
            df_fyers = try_fyers(ticker, interval, fyers_days)
            if df_fyers is not None and not df_fyers.empty:
                df = df_fyers
                source = "Fyers"
                print(f"  [{interval}] Fyers returned {len(df)} candles")

            # yfinance fallback or supplement
            print(f"  [{interval}] Fetching yfinance ({yf_max_days} days)...")
            df_yf = fetch_yfinance(ticker, interval=interval, days=yf_max_days)
            if not df_yf.empty:
                print(f"  [{interval}] yfinance returned {len(df_yf)} candles")
                if df is None or df.empty:
                    df = df_yf
                    source = "yfinance"
                else:
                    # Merge: combine Fyers + yfinance, keep unique timestamps
                    import pandas as pd
                    df = pd.concat([df, df_yf], ignore_index=True)
                    df = df.drop_duplicates(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)
                    source = "Fyers+yfinance"
                    print(f"  [{interval}] Combined: {len(df)} unique candles")

            if df is None or df.empty:
                print(f"  [{interval}] No data available!")
                continue

            print(f"  [{interval}] Source: {source}")
            print(f"  [{interval}] Range: {df['datetime'].min()} to {df['datetime'].max()}")

            inserted = upsert_prices(df, ticker=ticker, interval=interval)
            print(f"  [{interval}] Stored {inserted} new rows (total in DB will be higher with existing)")
            total += len(df)
            grand_new += inserted

            time.sleep(1)  # Rate limit

        time.sleep(2)  # Between tickers

    print(f"\n{'=' * 70}")
    print(f"DONE - {total} candles fetched, {grand_new} new rows inserted")
    print("=" * 70)

    # Print summary of all data in DB
    print(f"\n{'=' * 70}")
    print("  DATABASE SUMMARY")
    print(f"{'=' * 70}")
    for ticker in TICKERS:
        print(f"\n  {ticker}:")
        for interval in ["5m", "15m", "1d"]:
            df = get_prices(ticker, interval)
            if not df.empty:
                print(f"    {interval:>4}: {len(df):>6} bars  ({df['datetime'].min()} to {df['datetime'].max()})")
            else:
                print(f"    {interval:>4}:      0 bars")


if __name__ == "__main__":
    main()
