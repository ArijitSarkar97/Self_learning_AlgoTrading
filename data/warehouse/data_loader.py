"""
Data Warehouse API — unified interface for all data operations.

Functions:
    load_data(symbol, timeframe)    — Read from warehouse
    get_latest_data(symbol)         — Most recent candles
    update_data(symbol)             — Fetch + merge + store new data
    bulk_download(symbols)          — Mass historical download
    sync_all()                      — Full warehouse sync
    get_stats()                     — Warehouse statistics

This is the main entry point for backtesting, ML, and live trading.
"""

from __future__ import annotations

import time
import pandas as pd
from typing import Optional

from config.logging_config import get_logger
from data.warehouse.warehouse_config import (
    get_all_symbols, get_timeframes, get_source_config, load_config,
)
from data.warehouse.downloader_fyers import fetch_historical as fetch_fyers
from data.warehouse.downloader_yahoo import fetch_historical as fetch_yahoo
from data.warehouse.data_cleaner import clean
from data.warehouse.data_validator import validate
from data.warehouse.data_merger import merge_datasets, fill_gaps
from data.warehouse.data_storage import (
    store_data, load_data as _load, read_parquet, get_parquet_info,
    get_warehouse_stats,
)

logger = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ═══════════════════════════════════════════════════════════════════════════════


def load_data(
    symbol: str,
    timeframe: str = "1d",
    start: Optional[str] = None,
    end: Optional[str] = None,
    limit: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load OHLCV data from the warehouse.

    Args:
        symbol:    ticker (e.g. RELIANCE.NS, BTC-USD)
        timeframe: interval (5m, 15m, 1h, 1d)
        start:     start date YYYY-MM-DD
        end:       end date YYYY-MM-DD
        limit:     max rows (from most recent)

    Returns:
        Clean DataFrame: datetime, open, high, low, close, volume
    """
    df = _load(symbol, timeframe, start=start, end=end, limit=limit)

    if df.empty:
        logger.info("No data in warehouse for %s [%s], fetching...", symbol, timeframe)
        df = update_data(symbol, timeframe)

    return df


def get_latest_data(
    symbol: str,
    timeframe: str = "1d",
    bars: int = 100,
) -> pd.DataFrame:
    """
    Get the most recent N candles for a symbol.

    Args:
        symbol:    ticker
        timeframe: interval
        bars:      number of recent candles

    Returns:
        DataFrame with latest candles
    """
    return _load(symbol, timeframe, limit=bars)


def update_data(
    symbol: str,
    timeframe: str = "1d",
    years: int = 10,
    force_full: bool = False,
) -> pd.DataFrame:
    """
    Fetch new data from all sources, merge, clean, and store.

    Incremental by default — only fetches data newer than what's stored.
    Set force_full=True for complete re-download.

    Args:
        symbol:     ticker
        timeframe:  interval
        years:      max history in years
        force_full: ignore existing data, re-fetch everything

    Returns:
        Updated DataFrame
    """
    logger.info("Updating %s [%s]...", symbol, timeframe)

    # Check existing data
    existing = pd.DataFrame()
    if not force_full:
        existing = read_parquet(symbol, timeframe)

    # Determine fetch range
    if not existing.empty and not force_full:
        last_date = existing["datetime"].max()
        # Fetch from 2 days before last date for overlap
        start = (last_date - pd.Timedelta(days=2)).strftime("%Y-%m-%d")
        end = pd.Timestamp.now().strftime("%Y-%m-%d")
        logger.info("  Incremental: %s → %s (%d existing rows)", start, end, len(existing))
    else:
        start = None
        end = None

    # ── Fetch from all sources ──────────────────────────────────────────
    datasets = []

    # Source 1: Fyers (primary for NSE/BSE/MCX)
    fyers_cfg = get_source_config("fyers")
    if fyers_cfg.get("enabled", True):
        try:
            days = years * 365 if start is None else None
            df_fyers = fetch_fyers(symbol, interval=timeframe, days=days, start=start, end=end)
            if not df_fyers.empty:
                df_fyers.attrs["source"] = "fyers"
                datasets.append(df_fyers)
        except Exception as exc:
            logger.debug("Fyers fetch skipped for %s: %s", symbol, exc)

    # Source 2: Yahoo (always available)
    yahoo_cfg = get_source_config("yahoo")
    if yahoo_cfg.get("enabled", True):
        try:
            df_yahoo = fetch_yahoo(symbol, interval=timeframe, years=years, start=start, end=end)
            if not df_yahoo.empty:
                df_yahoo.attrs["source"] = "yahoo"
                datasets.append(df_yahoo)
        except Exception as exc:
            logger.warning("Yahoo fetch failed for %s: %s", symbol, exc)

    if not datasets:
        logger.warning("No data from any source for %s [%s]", symbol, timeframe)
        return existing

    # ── Merge sources ───────────────────────────────────────────────────
    merged = merge_datasets(datasets, ticker=symbol, interval=timeframe)

    # Fill gaps from existing data
    if not existing.empty:
        merged = fill_gaps(merged, existing, ticker=symbol, interval=timeframe)

    # ── Clean ───────────────────────────────────────────────────────────
    cleaned = clean(merged, ticker=symbol, interval=timeframe)

    # ── Validate ────────────────────────────────────────────────────────
    report = validate(cleaned, ticker=symbol, interval=timeframe)
    if report.warnings:
        logger.info("  Validation: %d warnings for %s", len(report.warnings), symbol)

    # ── Store ───────────────────────────────────────────────────────────
    result = store_data(cleaned, symbol, timeframe)
    logger.info("  Stored %s [%s]: parquet=%d, sqlite=%d",
                symbol, timeframe, result["parquet"], result["sqlite"])

    return cleaned


def bulk_download(
    symbols: Optional[list[str]] = None,
    timeframes: Optional[list[str]] = None,
    years: int = 10,
    delay: float = 1.0,
) -> dict:
    """
    Mass download historical data for multiple symbols and timeframes.

    Args:
        symbols:    list of tickers (default: all from config)
        timeframes: list of intervals (default: all from config)
        years:      years of history
        delay:      delay between tickers (rate limiting)

    Returns:
        Summary dict with counts
    """
    symbols = symbols or get_all_symbols()
    timeframes = timeframes or get_timeframes()

    total = len(symbols) * len(timeframes)
    logger.info("=" * 70)
    logger.info("BULK DOWNLOAD: %d symbols × %d timeframes = %d jobs",
                len(symbols), len(timeframes), total)
    logger.info("=" * 70)

    summary = {"success": 0, "failed": 0, "total_rows": 0, "errors": []}

    for i, symbol in enumerate(symbols, 1):
        for j, tf in enumerate(timeframes, 1):
            job = (i - 1) * len(timeframes) + j
            logger.info("[%d/%d] %s [%s]", job, total, symbol, tf)

            try:
                df = update_data(symbol, tf, years=years)
                if not df.empty:
                    summary["success"] += 1
                    summary["total_rows"] += len(df)
                else:
                    summary["failed"] += 1
                    summary["errors"].append(f"{symbol}:{tf} (empty)")
            except Exception as exc:
                summary["failed"] += 1
                summary["errors"].append(f"{symbol}:{tf} ({exc})")
                logger.error("  FAILED: %s", exc)

            time.sleep(delay)

    logger.info("=" * 70)
    logger.info("BULK DOWNLOAD COMPLETE: %d ok, %d failed, %d total rows",
                summary["success"], summary["failed"], summary["total_rows"])
    logger.info("=" * 70)

    return summary


def sync_all(years: int = 10, delay: float = 1.0) -> dict:
    """
    Full warehouse sync — incremental update for all symbols and timeframes.
    Uses existing data as baseline and only fetches new data.
    """
    return bulk_download(years=years, delay=delay)


def get_stats() -> list[dict]:
    """Get warehouse statistics for all stored data."""
    return get_warehouse_stats()


def print_stats():
    """Print warehouse statistics to console."""
    stats = get_stats()
    if not stats:
        print("Warehouse is empty.")
        return

    print(f"\n{'Exchange':<10} {'Symbol':<15} {'Interval':<10} {'Rows':>8} {'Size(MB)':>10} {'From':>12} {'To':>12}")
    print("-" * 80)
    total_rows = 0
    total_size = 0
    for s in stats:
        if s.get("rows", 0) > 0:
            print(f"{s['exchange']:<10} {s['symbol']:<15} {s['interval']:<10} "
                  f"{s['rows']:>8} {s.get('size_mb', 0):>10.3f} "
                  f"{s.get('first_date', ''):>12} {s.get('last_date', ''):>12}")
            total_rows += s["rows"]
            total_size += s.get("size_mb", 0)

    print("-" * 80)
    print(f"Total: {total_rows:,} rows, {total_size:.2f} MB\n")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    from config.logging_config import setup_logging
    setup_logging("INFO")

    parser = argparse.ArgumentParser(description="Data Warehouse CLI")
    sub = parser.add_subparsers(dest="command")

    # Download command
    dl = sub.add_parser("download", help="Download data for symbols")
    dl.add_argument("--symbols", nargs="+", help="Specific symbols")
    dl.add_argument("--timeframes", nargs="+", help="Specific timeframes")
    dl.add_argument("--years", type=int, default=10)
    dl.add_argument("--delay", type=float, default=1.0)

    # Update command
    up = sub.add_parser("update", help="Update a single symbol")
    up.add_argument("symbol", help="Ticker symbol")
    up.add_argument("--timeframe", default="1d")
    up.add_argument("--years", type=int, default=10)
    up.add_argument("--full", action="store_true")

    # Sync command
    sub.add_parser("sync", help="Full warehouse sync")

    # Stats command
    sub.add_parser("stats", help="Show warehouse statistics")

    # Import CSV command
    imp = sub.add_parser("import-csv", help="Import CSV files from import directory")

    args = parser.parse_args()

    if args.command == "download":
        bulk_download(symbols=args.symbols, timeframes=args.timeframes,
                      years=args.years, delay=args.delay)
    elif args.command == "update":
        df = update_data(args.symbol, args.timeframe, years=args.years, force_full=args.full)
        if not df.empty:
            print(f"\n{args.symbol} [{args.timeframe}]: {len(df)} rows")
            print(f"Range: {df['datetime'].min()} → {df['datetime'].max()}")
            print(df.tail())
    elif args.command == "sync":
        sync_all()
    elif args.command == "stats":
        print_stats()
    elif args.command == "import-csv":
        from data.warehouse.csv_loader import import_all_csv
        import_all_csv()
    else:
        parser.print_help()
