"""
Feature pipeline: fetch → validate → compute indicators → store in DB.

Usage:
    python -m data.features.pipeline RELIANCE.NS --interval 15m
"""

import argparse
import sys

import pandas as pd

from config.logging_config import get_logger, setup_logging
from config.settings import DEFAULT_INTERVAL, INTRADAY_LOOKBACK_DAYS
from data.ingestion.fetcher import fetch_with_fallback
from data.ingestion.validator import validate
from data.features.indicators import compute_all_indicators
from data.storage import database as db

logger = get_logger(__name__)


def run_pipeline(
    ticker: str,
    interval: str = DEFAULT_INTERVAL,
    days: int = INTRADAY_LOOKBACK_DAYS,
    store: bool = True,
) -> pd.DataFrame:
    """
    Full pipeline for one ticker:
      1. Fetch OHLCV
      2. Validate data quality
      3. Compute technical indicators
      4. Store raw prices and features in SQLite
      5. Return the enriched DataFrame

    Args:
        ticker  : e.g. 'RELIANCE.NS'
        interval: '5m', '15m', '1d', etc.
        days    : lookback window in days
        store   : if True, persist to DB (set False for dry-run / testing)

    Returns:
        DataFrame with OHLCV + all indicator columns, or empty DataFrame on failure.
    """
    logger.info("Pipeline start: %s [%s] lookback=%dd", ticker, interval, days)

    # 1. Fetch
    df = fetch_with_fallback(ticker, interval=interval, days=days)
    if df.empty:
        logger.error("Pipeline aborted: no data for %s", ticker)
        return pd.DataFrame()

    # 2. Validate
    result = validate(df, ticker, interval)
    if not result.is_valid:
        logger.error("Pipeline aborted: validation failed for %s", ticker)
        return pd.DataFrame()

    # 3. Store raw prices
    if store:
        db.init_db()
        inserted = db.upsert_prices(df, ticker=ticker, interval=interval)
        logger.info("Stored %d new raw price rows for %s", inserted, ticker)

    # 4. Compute indicators
    df_features = compute_all_indicators(df)

    # 5. Store features
    if store:
        inserted_f = db.upsert_features(df_features, ticker=ticker, interval=interval)
        logger.info("Stored %d new feature rows for %s", inserted_f, ticker)

    logger.info("Pipeline complete: %s — %d rows", ticker, len(df_features))
    return df_features


def run_pipeline_for_watchlist(
    tickers: list[str],
    interval: str = DEFAULT_INTERVAL,
    days: int = INTRADAY_LOOKBACK_DAYS,
) -> dict[str, pd.DataFrame]:
    """Run the pipeline for multiple tickers."""
    results = {}
    for ticker in tickers:
        try:
            results[ticker] = run_pipeline(ticker, interval=interval, days=days)
        except Exception as exc:
            logger.error("Pipeline failed for %s: %s", ticker, exc)
            results[ticker] = pd.DataFrame()
    return results


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    setup_logging()
    parser = argparse.ArgumentParser(description="Run feature pipeline for a ticker")
    parser.add_argument("ticker", help="Ticker symbol, e.g. RELIANCE.NS")
    parser.add_argument("--interval", default=DEFAULT_INTERVAL, help="Data interval (default: 15m)")
    parser.add_argument("--days", type=int, default=INTRADAY_LOOKBACK_DAYS, help="Lookback days")
    parser.add_argument("--no-store", action="store_true", help="Dry run — don't write to DB")
    args = parser.parse_args()

    df = run_pipeline(args.ticker, interval=args.interval, days=args.days, store=not args.no_store)
    if not df.empty:
        print(f"\nPipeline succeeded. Last 5 rows:\n{df.tail()}")
        print(f"\nColumns: {list(df.columns)}")
    else:
        print("Pipeline failed — check logs.")
        sys.exit(1)
