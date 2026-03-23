"""
CSV vendor data loader.

Imports OHLCV data from CSV files into the warehouse.
Supports various date formats and column name conventions.

Usage:
    # Drop files into csv_import/ directory with naming convention:
    #   RELIANCE_5m.csv
    #   HDFCBANK_1d.csv
    #   CRUDEOIL_15m.csv
    #
    # Or call directly:
    #   from data.warehouse.csv_loader import load_csv
    #   df = load_csv("path/to/data.csv", ticker="RELIANCE.NS", interval="5m")
"""

from __future__ import annotations

import re
import pandas as pd
from pathlib import Path
from typing import Optional

from config.logging_config import get_logger
from data.warehouse.warehouse_config import get_source_config, get_storage_config
from data.warehouse.data_cleaner import clean
from data.warehouse.data_validator import validate

logger = get_logger(__name__)

# Common column name mappings vendors use
_COLUMN_ALIASES = {
    "datetime": ["datetime", "date", "time", "timestamp", "dt", "date_time"],
    "open": ["open", "o", "open_price", "opening"],
    "high": ["high", "h", "high_price", "highest"],
    "low": ["low", "l", "low_price", "lowest"],
    "close": ["close", "c", "close_price", "closing", "ltp", "last"],
    "volume": ["volume", "vol", "v", "qty", "quantity", "traded_volume"],
}


def _map_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map vendor column names to standard OHLCV names."""
    df.columns = [c.strip().lower() for c in df.columns]

    rename_map = {}
    for standard, aliases in _COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in df.columns and standard not in df.columns:
                rename_map[alias] = standard
                break

    if rename_map:
        df = df.rename(columns=rename_map)

    return df


def _parse_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """Try multiple datetime formats."""
    cfg = get_source_config("csv")
    formats = cfg.get("datetime_formats", ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d"])

    if "datetime" not in df.columns:
        logger.error("No datetime column found")
        return df

    # Try pandas auto-parse first
    try:
        df["datetime"] = pd.to_datetime(df["datetime"])
        return df
    except Exception:
        pass

    # Try specified formats
    for fmt in formats:
        try:
            df["datetime"] = pd.to_datetime(df["datetime"], format=fmt)
            return df
        except Exception:
            continue

    # Last resort: coerce
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    return df


def _parse_filename(filename: str) -> tuple[Optional[str], Optional[str]]:
    """
    Extract ticker and interval from filename.
    Expects: RELIANCE_5m.csv, HDFCBANK_1d.csv, etc.
    """
    stem = Path(filename).stem
    match = re.match(r"^(.+?)_(\d+[mhdw]|1wk)$", stem, re.IGNORECASE)
    if match:
        ticker = match.group(1).upper()
        interval = match.group(2).lower()
        # Add .NS suffix if no exchange suffix
        if not any(ticker.endswith(s) for s in (".NS", ".BO", ".MCX", "-USD")):
            ticker = f"{ticker}.NS"
        return ticker, interval
    return None, None


def load_csv(
    filepath: str | Path,
    ticker: Optional[str] = None,
    interval: Optional[str] = None,
    validate_data: bool = True,
) -> pd.DataFrame:
    """
    Load OHLCV data from a CSV file.

    Args:
        filepath:      path to CSV file
        ticker:        symbol (auto-detected from filename if not provided)
        interval:      timeframe (auto-detected from filename if not provided)
        validate_data: run validation checks

    Returns:
        Cleaned DataFrame with columns: datetime, open, high, low, close, volume
    """
    filepath = Path(filepath)

    if not filepath.exists():
        logger.error("CSV file not found: %s", filepath)
        return pd.DataFrame()

    # Auto-detect ticker/interval from filename
    if ticker is None or interval is None:
        auto_ticker, auto_interval = _parse_filename(filepath.name)
        ticker = ticker or auto_ticker or "UNKNOWN"
        interval = interval or auto_interval or "1d"

    logger.info("Loading CSV: %s → %s [%s]", filepath.name, ticker, interval)

    try:
        df = pd.read_csv(filepath)
    except Exception as exc:
        logger.error("Failed to read CSV %s: %s", filepath, exc)
        return pd.DataFrame()

    if df.empty:
        logger.warning("CSV file is empty: %s", filepath)
        return pd.DataFrame()

    # Map columns
    df = _map_columns(df)
    df = _parse_datetime(df)

    # Validate required columns
    required = {"datetime", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        logger.error("CSV %s missing columns: %s (found: %s)",
                      filepath.name, missing, list(df.columns))
        return pd.DataFrame()

    if "volume" not in df.columns:
        df["volume"] = 0

    # Clean
    df = clean(df, ticker=ticker, interval=interval)
    df.attrs["source"] = "csv"
    df.attrs["ticker"] = ticker

    # Validate
    if validate_data:
        report = validate(df, ticker=ticker, interval=interval)
        if not report.is_valid:
            logger.warning("CSV validation failed for %s: %s", filepath.name, report.errors)

    logger.info("CSV loaded: %s → %d rows", filepath.name, len(df))
    return df


def scan_import_directory() -> list[dict]:
    """
    Scan the csv_import directory for files to import.

    Returns list of dicts: {filepath, ticker, interval}
    """
    cfg = get_storage_config()
    import_dir = Path(cfg.get("csv_import_dir", "data/warehouse/csv_import"))
    import_dir.mkdir(parents=True, exist_ok=True)

    files = []
    for f in sorted(import_dir.glob("*.csv")):
        ticker, interval = _parse_filename(f.name)
        files.append({
            "filepath": f,
            "ticker": ticker or "UNKNOWN",
            "interval": interval or "1d",
            "size_mb": f.stat().st_size / (1024 * 1024),
        })

    return files


def import_all_csv() -> dict:
    """Import all CSV files from the import directory into the warehouse."""
    from data.warehouse.data_storage import store_data

    files = scan_import_directory()
    if not files:
        logger.info("No CSV files found in import directory")
        return {"imported": 0, "failed": 0}

    results = {"imported": 0, "failed": 0, "details": []}

    for f in files:
        try:
            df = load_csv(f["filepath"], ticker=f["ticker"], interval=f["interval"])
            if not df.empty:
                store_data(df, f["ticker"], f["interval"])
                results["imported"] += 1
                results["details"].append(f"{f['ticker']} [{f['interval']}]: {len(df)} rows")
            else:
                results["failed"] += 1
        except Exception as exc:
            logger.error("CSV import failed for %s: %s", f["filepath"].name, exc)
            results["failed"] += 1

    logger.info("CSV import complete: %d imported, %d failed",
                results["imported"], results["failed"])
    return results
