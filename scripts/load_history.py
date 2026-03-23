"""
Bulk-load historical data from Fyers for all watchlist tickers.

Usage:
    python -m scripts.load_history                    # 5 years daily for all tickers
    python -m scripts.load_history --days 1825        # custom days
    python -m scripts.load_history --ticker TCS.NS    # single ticker
    python -m scripts.load_history --interval 15m --days 90  # intraday
"""

import argparse
import sys
import os
import time

# Fix Windows console encoding
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.logging_config import setup_logging, get_logger
from data.storage.database import init_db, upsert_prices
from data.ingestion.fyers_fetcher import fetch_historical

setup_logging("INFO")
logger = get_logger(__name__)

WATCHLIST = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "CRUDEOIL.MCX", "GOLD.MCX", "SILVER.MCX", "NATURALGAS.MCX",
]


def load_ticker(ticker: str, interval: str, days: int) -> int:
    """Fetch and store historical data for a single ticker. Returns row count."""
    print(f"\n{'='*60}")
    print(f"Loading {ticker} [{interval}] — {days} days of history")
    print(f"{'='*60}")

    df = fetch_historical(ticker, interval=interval, days=days)
    if df.empty:
        print(f"  No data returned for {ticker}")
        return 0

    print(f"  Fetched {len(df)} candles")
    print(f"  Date range: {df['datetime'].min()} to {df['datetime'].max()}")

    init_db()
    inserted = upsert_prices(df, ticker=ticker, interval=interval)
    print(f"  Stored {inserted} new rows in database")

    return len(df)


def main():
    parser = argparse.ArgumentParser(description="Load historical data from Fyers")
    parser.add_argument("--ticker", type=str, help="Single ticker (default: all watchlist)")
    parser.add_argument("--interval", type=str, default="1d", help="Interval (default: 1d)")
    parser.add_argument("--days", type=int, default=1825, help="Days of history (default: 1825 = 5 years)")
    args = parser.parse_args()

    tickers = [args.ticker] if args.ticker else WATCHLIST
    total_rows = 0

    print(f"\nLoading {len(tickers)} ticker(s) — {args.days} days of {args.interval} data")
    print(f"{'='*60}")

    for ticker in tickers:
        try:
            rows = load_ticker(ticker, args.interval, args.days)
            total_rows += rows
        except Exception as exc:
            print(f"  ERROR loading {ticker}: {exc}")
        time.sleep(1)  # Rate limit

    print(f"\n{'='*60}")
    print(f"DONE — Total: {total_rows} candles loaded across {len(tickers)} tickers")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
