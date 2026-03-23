"""
Dual storage layer: Parquet (primary) + SQLite (secondary).

Parquet: fast columnar storage for backtesting — organised by symbol/interval.
SQLite:  existing database for features, signals, and model tracking.

Directory structure:
    parquet_store/
        NSE/
            RELIANCE/
                5m.parquet
                15m.parquet
                1h.parquet
                1d.parquet
        MCX/
            CRUDEOIL/
                5m.parquet
                1d.parquet
        CRYPTO/
            BTC/
                5m.parquet
                1d.parquet
"""

from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from typing import Optional

from config.logging_config import get_logger
from data.warehouse.warehouse_config import get_parquet_root, get_storage_config

logger = get_logger(__name__)

# Arrow schema for OHLCV data — enforces types for consistent storage
_OHLCV_SCHEMA = pa.schema([
    ("datetime", pa.timestamp("us")),
    ("open", pa.float64()),
    ("high", pa.float64()),
    ("low", pa.float64()),
    ("close", pa.float64()),
    ("volume", pa.float64()),
])


def _ticker_to_path(ticker: str) -> tuple[str, str]:
    """Convert ticker symbol to exchange/name for directory structure."""
    if ticker.endswith(".NS"):
        return "NSE", ticker[:-3]
    elif ticker.endswith(".BO"):
        return "BSE", ticker[:-3]
    elif ticker.endswith(".MCX"):
        return "MCX", ticker[:-4]
    elif ticker.endswith("-USD"):
        return "CRYPTO", ticker[:-4]
    elif ticker.startswith("^"):
        return "INDEX", ticker[1:]
    else:
        return "OTHER", ticker


def _get_parquet_path(ticker: str, interval: str) -> Path:
    """Get the parquet file path for a ticker + interval."""
    root = get_parquet_root()
    exchange, name = _ticker_to_path(ticker)
    dirpath = root / exchange / name
    dirpath.mkdir(parents=True, exist_ok=True)
    return dirpath / f"{interval}.parquet"


# ── Parquet Operations ──────────────────────────────────────────────────────

def store_parquet(df: pd.DataFrame, ticker: str, interval: str) -> int:
    """
    Store/append OHLCV data to parquet file.
    Merges with existing data, deduplicates by datetime.
    Returns total row count after merge.
    """
    if df is None or df.empty:
        return 0

    filepath = _get_parquet_path(ticker, interval)

    # Prepare new data
    new_df = df[["datetime", "open", "high", "low", "close", "volume"]].copy()
    new_df["datetime"] = pd.to_datetime(new_df["datetime"])
    for col in ["open", "high", "low", "close", "volume"]:
        new_df[col] = pd.to_numeric(new_df[col], errors="coerce")
    new_df = new_df.dropna(subset=["datetime", "close"])

    # Merge with existing
    if filepath.exists():
        try:
            existing = pd.read_parquet(filepath)
            existing["datetime"] = pd.to_datetime(existing["datetime"])
            combined = pd.concat([existing, new_df], ignore_index=True)
        except Exception as exc:
            logger.warning("Failed to read existing parquet %s, overwriting: %s", filepath, exc)
            combined = new_df
    else:
        combined = new_df

    # Deduplicate and sort
    combined = combined.drop_duplicates(subset=["datetime"], keep="last")
    combined = combined.sort_values("datetime").reset_index(drop=True)

    # Write with schema enforcement
    try:
        table = pa.Table.from_pandas(combined, schema=_OHLCV_SCHEMA, preserve_index=False)
        pq.write_table(table, filepath, compression="snappy")
        logger.debug("Parquet stored: %s [%s] → %d rows", ticker, interval, len(combined))
    except Exception as exc:
        logger.error("Failed to write parquet %s: %s", filepath, exc)
        # Fallback: write without schema enforcement
        combined.to_parquet(filepath, engine="pyarrow", compression="snappy", index=False)

    return len(combined)


def read_parquet(
    ticker: str,
    interval: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    limit: Optional[int] = None,
) -> pd.DataFrame:
    """
    Read OHLCV data from parquet file.

    Args:
        ticker:   symbol (e.g. RELIANCE.NS)
        interval: timeframe (e.g. 5m, 1d)
        start:    filter start date YYYY-MM-DD
        end:      filter end date YYYY-MM-DD
        limit:    max rows to return (from end)

    Returns:
        DataFrame with OHLCV columns
    """
    filepath = _get_parquet_path(ticker, interval)

    if not filepath.exists():
        return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])

    try:
        df = pd.read_parquet(filepath)
    except Exception as exc:
        logger.error("Failed to read parquet %s: %s", filepath, exc)
        return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])

    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime")

    # Apply date filters
    if start:
        df = df[df["datetime"] >= pd.Timestamp(start)]
    if end:
        df = df[df["datetime"] <= pd.Timestamp(end)]

    # Apply limit (from end)
    if limit and len(df) > limit:
        df = df.tail(limit)

    return df.reset_index(drop=True)


def get_parquet_info(ticker: str, interval: str) -> dict:
    """Get metadata about stored parquet file."""
    filepath = _get_parquet_path(ticker, interval)
    if not filepath.exists():
        return {"exists": False}

    try:
        meta = pq.read_metadata(filepath)
        df = pd.read_parquet(filepath, columns=["datetime"])
        return {
            "exists": True,
            "rows": meta.num_rows,
            "size_mb": round(filepath.stat().st_size / (1024 * 1024), 2),
            "first_date": str(df["datetime"].min()),
            "last_date": str(df["datetime"].max()),
            "filepath": str(filepath),
        }
    except Exception:
        return {"exists": True, "error": "unreadable"}


# ── SQLite Operations (delegate to existing database.py) ────────────────────

def store_sqlite(df: pd.DataFrame, ticker: str, interval: str) -> int:
    """Store data in the existing SQLite database."""
    from data.storage.database import init_db, upsert_prices
    init_db()
    return upsert_prices(df, ticker=ticker, interval=interval)


def read_sqlite(
    ticker: str,
    interval: str,
    limit: Optional[int] = None,
) -> pd.DataFrame:
    """Read data from the existing SQLite database."""
    from data.storage.database import init_db, get_prices
    init_db()
    return get_prices(ticker, interval, limit=limit)


# ── Unified Store/Read ──────────────────────────────────────────────────────

def store_data(df: pd.DataFrame, ticker: str, interval: str) -> dict:
    """
    Store OHLCV data in both Parquet and SQLite.
    Returns dict with row counts for each store.
    """
    result = {"parquet": 0, "sqlite": 0}

    if df is None or df.empty:
        return result

    # Store in Parquet (primary — fast for backtesting)
    try:
        result["parquet"] = store_parquet(df, ticker, interval)
    except Exception as exc:
        logger.error("Parquet store failed for %s [%s]: %s", ticker, interval, exc)

    # Store in SQLite (secondary — for API/features/signals)
    try:
        result["sqlite"] = store_sqlite(df, ticker, interval)
    except Exception as exc:
        logger.error("SQLite store failed for %s [%s]: %s", ticker, interval, exc)

    return result


def load_data(
    ticker: str,
    interval: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    limit: Optional[int] = None,
    source: str = "parquet",
) -> pd.DataFrame:
    """
    Load OHLCV data from the warehouse.

    Args:
        ticker:   symbol
        interval: timeframe
        start:    start date filter
        end:      end date filter
        limit:    max rows
        source:   "parquet" (fast) or "sqlite"

    Returns:
        DataFrame with OHLCV columns
    """
    if source == "parquet":
        df = read_parquet(ticker, interval, start=start, end=end, limit=limit)
        if df.empty:
            # Fallback to SQLite
            df = read_sqlite(ticker, interval, limit=limit)
    else:
        df = read_sqlite(ticker, interval, limit=limit)

    return df


# ── Warehouse Stats ─────────────────────────────────────────────────────────

def get_warehouse_stats() -> list[dict]:
    """Get statistics for all stored data."""
    root = get_parquet_root()
    stats = []

    for exchange_dir in sorted(root.iterdir()):
        if not exchange_dir.is_dir():
            continue
        for symbol_dir in sorted(exchange_dir.iterdir()):
            if not symbol_dir.is_dir():
                continue
            for pq_file in sorted(symbol_dir.glob("*.parquet")):
                interval = pq_file.stem
                try:
                    meta = pq.read_metadata(pq_file)
                    df = pd.read_parquet(pq_file, columns=["datetime"])
                    stats.append({
                        "exchange": exchange_dir.name,
                        "symbol": symbol_dir.name,
                        "interval": interval,
                        "rows": meta.num_rows,
                        "size_mb": round(pq_file.stat().st_size / (1024 * 1024), 3),
                        "first_date": str(df["datetime"].min())[:10],
                        "last_date": str(df["datetime"].max())[:10],
                    })
                except Exception:
                    stats.append({
                        "exchange": exchange_dir.name,
                        "symbol": symbol_dir.name,
                        "interval": interval,
                        "rows": -1,
                        "error": "unreadable",
                    })

    return stats
