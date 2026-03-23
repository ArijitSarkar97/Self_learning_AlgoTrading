"""
Bulk historical data loader.

Fetches maximum available history for all tickers across multiple intervals
and stores in the database. Supports incremental updates — only fetches
data newer than what's already stored.

Usage:
    # Full initial load (all tickers, all intervals)
    python -m data.ingestion.bulk_loader

    # Specific tickers only
    python -m data.ingestion.bulk_loader --tickers RELIANCE.NS TCS.NS

    # Specific interval only
    python -m data.ingestion.bulk_loader --interval 5m

    # Incremental update (only fetch new data since last stored)
    python -m data.ingestion.bulk_loader --incremental

    # Daily data only, 10 years
    python -m data.ingestion.bulk_loader --interval 1d --years 10
"""

import argparse
import sys
import time
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import yfinance as yf

from config.logging_config import get_logger, setup_logging
from config.settings import WATCHLIST, COMMODITY_WATCHLIST, CRYPTO_WATCHLIST
from data.storage import database as db
from data.ingestion.fetcher import _normalise
from data.ingestion.validator import validate

logger = get_logger(__name__)

# yfinance max lookback per interval
YF_MAX_DAYS = {
    "1m": 7,
    "2m": 60,
    "5m": 60,
    "15m": 60,
    "30m": 60,
    "1h": 730,
    "1d": 365 * 25,   # effectively unlimited
    "1wk": 365 * 25,
}


def get_last_stored_date(ticker: str, interval: str) -> Optional[datetime]:
    """Get the most recent datetime stored in DB for this ticker+interval."""
    with db.get_connection() as conn:
        row = conn.execute(
            "SELECT MAX(datetime) FROM raw_prices WHERE ticker = ? AND interval = ?",
            (ticker, interval),
        ).fetchone()
    if row and row[0]:
        return pd.to_datetime(row[0])
    return None


def get_stored_count(ticker: str, interval: str) -> int:
    """Get count of rows stored for this ticker+interval."""
    with db.get_connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*) FROM raw_prices WHERE ticker = ? AND interval = ?",
            (ticker, interval),
        ).fetchone()
    return row[0] if row else 0


def fetch_yf_chunked(
    ticker: str,
    interval: str,
    start_date: datetime,
    end_date: datetime,
) -> pd.DataFrame:
    """
    Fetch data from yfinance in chunks to handle large date ranges.
    yfinance can be flaky with very large ranges, so we chunk by period.
    """
    # Chunk sizes based on interval to stay within yfinance limits
    if interval in ("1m",):
        chunk_days = 6
    elif interval in ("2m", "5m", "15m", "30m"):
        chunk_days = 55
    elif interval in ("1h",):
        chunk_days = 700
    else:
        chunk_days = 365 * 2  # daily/weekly — 2 year chunks

    all_dfs = []
    current_start = start_date

    while current_start < end_date:
        current_end = min(current_start + timedelta(days=chunk_days), end_date)

        start_str = current_start.strftime("%Y-%m-%d")
        end_str = current_end.strftime("%Y-%m-%d")

        logger.info("  Chunk: %s [%s] %s → %s", ticker, interval, start_str, end_str)

        try:
            tkr = yf.Ticker(ticker)
            df = tkr.history(start=start_str, end=end_str, interval=interval, auto_adjust=True)

            if not df.empty:
                df = _normalise(df)
                all_dfs.append(df)
                logger.info("    Got %d rows", len(df))
            else:
                logger.debug("    No data for this chunk")
        except Exception as exc:
            logger.warning("    Chunk failed: %s", exc)

        current_start = current_end
        time.sleep(0.5)  # Rate limit

    if not all_dfs:
        return pd.DataFrame()

    combined = pd.concat(all_dfs, ignore_index=True)
    # Remove duplicates by datetime
    combined = combined.drop_duplicates(subset=["datetime"], keep="last")
    combined = combined.sort_values("datetime").reset_index(drop=True)
    return combined


def load_ticker(
    ticker: str,
    interval: str = "1d",
    years: int = 10,
    incremental: bool = True,
) -> int:
    """
    Load historical data for a single ticker+interval.

    Returns number of new rows inserted.
    """
    max_yf_days = YF_MAX_DAYS.get(interval, 60)
    requested_days = years * 365
    lookback_days = min(requested_days, max_yf_days)

    end_date = datetime.now()

    if incremental:
        last_date = get_last_stored_date(ticker, interval)
        if last_date:
            # Fetch from 2 days before last stored date (overlap for safety)
            start_date = last_date - timedelta(days=2)
            existing = get_stored_count(ticker, interval)
            logger.info("%s [%s]: %d rows in DB, last=%s — fetching from %s",
                        ticker, interval, existing, last_date.date(), start_date.date())
        else:
            start_date = end_date - timedelta(days=lookback_days)
            logger.info("%s [%s]: No data in DB — full fetch from %s (%d days)",
                        ticker, interval, start_date.date(), lookback_days)
    else:
        start_date = end_date - timedelta(days=lookback_days)
        logger.info("%s [%s]: Full fetch from %s (%d days)",
                    ticker, interval, start_date.date(), lookback_days)

    # Fetch data
    df = fetch_yf_chunked(ticker, interval, start_date, end_date)

    if df.empty:
        logger.warning("%s [%s]: No data returned", ticker, interval)
        return 0

    # Validate
    result = validate(df, ticker, interval)
    if not result.is_valid:
        logger.warning("%s [%s]: Validation failed, storing anyway (best effort)", ticker, interval)

    # Store — INSERT OR IGNORE handles deduplication
    inserted = db.upsert_prices(df, ticker=ticker, interval=interval)
    total = get_stored_count(ticker, interval)
    logger.info("%s [%s]: Inserted %d new rows (total in DB: %d)", ticker, interval, inserted, total)
    return inserted


def bulk_load(
    tickers: list[str],
    intervals: list[str],
    years: int = 10,
    incremental: bool = True,
    delay_between_tickers: float = 1.0,
) -> dict:
    """
    Load data for all tickers across all intervals.

    Returns summary dict.
    """
    db.init_db()
    total_tickers = len(tickers)
    total_intervals = len(intervals)
    summary = {"total_inserted": 0, "failed": [], "success": 0}

    logger.info("=" * 60)
    logger.info("BULK LOADER: %d tickers × %d intervals = %d jobs",
                total_tickers, total_intervals, total_tickers * total_intervals)
    logger.info("Mode: %s | Years: %d", "incremental" if incremental else "full", years)
    logger.info("=" * 60)

    for i, ticker in enumerate(tickers, 1):
        for j, interval in enumerate(intervals, 1):
            job_num = (i - 1) * total_intervals + j
            total_jobs = total_tickers * total_intervals
            logger.info("[%d/%d] Loading %s [%s]...", job_num, total_jobs, ticker, interval)

            try:
                inserted = load_ticker(ticker, interval, years=years, incremental=incremental)
                summary["total_inserted"] += inserted
                summary["success"] += 1
            except Exception as exc:
                logger.error("[%d/%d] FAILED %s [%s]: %s", job_num, total_jobs, ticker, interval, exc)
                summary["failed"].append(f"{ticker}:{interval}")

            time.sleep(delay_between_tickers)

    logger.info("=" * 60)
    logger.info("BULK LOADER COMPLETE")
    logger.info("  Inserted: %d rows", summary["total_inserted"])
    logger.info("  Success: %d | Failed: %d", summary["success"], len(summary["failed"]))
    if summary["failed"]:
        logger.info("  Failed tickers: %s", ", ".join(summary["failed"]))
    logger.info("=" * 60)

    return summary


def print_db_stats():
    """Print current database statistics."""
    db.init_db()
    with db.get_connection() as conn:
        rows = conn.execute("""
            SELECT ticker, interval, COUNT(*) as cnt,
                   MIN(datetime) as first_date, MAX(datetime) as last_date
            FROM raw_prices
            GROUP BY ticker, interval
            ORDER BY ticker, interval
        """).fetchall()

    if not rows:
        print("Database is empty.")
        return

    print(f"\n{'Ticker':<20} {'Interval':<10} {'Rows':>8} {'From':>12} {'To':>12}")
    print("-" * 65)
    for r in rows:
        first = str(r["first_date"])[:10]
        last = str(r["last_date"])[:10]
        print(f"{r['ticker']:<20} {r['interval']:<10} {r['cnt']:>8} {first:>12} {last:>12}")
    print(f"\nTotal rows in database: {sum(r['cnt'] for r in rows):,}")


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    setup_logging("INFO")

    parser = argparse.ArgumentParser(description="Bulk load historical data for all tickers")
    parser.add_argument("--tickers", nargs="+", help="Specific tickers (default: all from settings)")
    parser.add_argument("--interval", help="Single interval to load (default: 1d and 5m)")
    parser.add_argument("--intervals", nargs="+", help="Multiple intervals to load")
    parser.add_argument("--years", type=int, default=10, help="Years of history to fetch (default: 10)")
    parser.add_argument("--incremental", action="store_true", default=True,
                        help="Only fetch new data since last stored (default)")
    parser.add_argument("--full", action="store_true", help="Full re-fetch ignoring existing data")
    parser.add_argument("--stats", action="store_true", help="Show database statistics and exit")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay between tickers in seconds")
    args = parser.parse_args()

    if args.stats:
        print_db_stats()
        sys.exit(0)

    # Tickers
    tickers = args.tickers or (WATCHLIST + COMMODITY_WATCHLIST + CRYPTO_WATCHLIST)

    # Intervals
    if args.interval:
        intervals = [args.interval]
    elif args.intervals:
        intervals = args.intervals
    else:
        intervals = ["1d", "5m"]  # Default: daily (10yr) + 5min (60 days)

    incremental = not args.full

    print(f"\nBulk loading {len(tickers)} tickers × {len(intervals)} intervals")
    print(f"Intervals: {intervals}")
    print(f"Mode: {'incremental' if incremental else 'full'}")
    print(f"Max years: {args.years}")
    print(f"Delay: {args.delay}s between tickers\n")

    summary = bulk_load(
        tickers=tickers,
        intervals=intervals,
        years=args.years,
        incremental=incremental,
        delay_between_tickers=args.delay,
    )

    print(f"\nDone! Inserted {summary['total_inserted']:,} rows.")
    if summary["failed"]:
        print(f"Failed: {len(summary['failed'])} — {', '.join(summary['failed'])}")

    print("\nDatabase stats:")
    print_db_stats()
