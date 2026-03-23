"""
Multi-source data merge engine.

Merges OHLCV data from multiple providers (Fyers, Yahoo, CSV) into a single
clean, deduplicated dataset.

Rules:
    1. Prefer Fyers data when available (most accurate for NSE/BSE)
    2. Use Yahoo for historical gaps
    3. CSV vendor data fills remaining gaps
    4. Remove duplicates, align timestamps
    5. Validate merged output
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Optional

from config.logging_config import get_logger

logger = get_logger(__name__)

# Priority order: higher = preferred when conflict
SOURCE_PRIORITY = {
    "fyers": 3,    # Highest: official exchange data
    "yahoo": 2,    # Mid: free, reliable for history
    "csv": 1,      # Lowest: vendor data (manual import)
}


def merge_datasets(
    datasets: list[pd.DataFrame],
    ticker: str = "",
    interval: str = "",
    prefer_source: Optional[str] = None,
) -> pd.DataFrame:
    """
    Merge multiple OHLCV DataFrames into one clean dataset.

    Each DataFrame should have columns: datetime, open, high, low, close, volume
    and optionally df.attrs["source"] for priority resolution.

    Args:
        datasets:      list of DataFrames to merge
        ticker:        symbol name for logging
        interval:      timeframe for logging
        prefer_source: override source priority (e.g. "fyers")

    Returns:
        Merged, deduplicated DataFrame sorted by datetime
    """
    # Filter out empty DataFrames
    valid = [df for df in datasets if df is not None and not df.empty]

    if not valid:
        logger.warning("No valid datasets to merge for %s [%s]", ticker, interval)
        return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])

    if len(valid) == 1:
        return _finalise(valid[0], ticker, interval)

    # Tag each row with its source and priority
    tagged = []
    for df in valid:
        df = df.copy()
        source = df.attrs.get("source", "unknown")
        df["_source"] = source
        df["_priority"] = SOURCE_PRIORITY.get(source, 0)
        if prefer_source and source == prefer_source:
            df["_priority"] = 99  # Override: always prefer this source

        tagged.append(df)

    # Concatenate all
    combined = pd.concat(tagged, ignore_index=True)
    combined["datetime"] = pd.to_datetime(combined["datetime"])

    # For daily data, round to date to align different time representations
    if interval in ("1d", "D", "1w", "W", "1wk"):
        combined["_date_key"] = combined["datetime"].dt.date
        # Sort by priority (desc) so highest priority appears first
        combined = combined.sort_values(["_date_key", "_priority"], ascending=[True, False])
        combined = combined.drop_duplicates(subset=["_date_key"], keep="first")
        combined = combined.drop(columns=["_date_key"])
    else:
        # For intraday, round to nearest second for alignment
        combined["_ts_key"] = combined["datetime"].dt.round("s")
        combined = combined.sort_values(["_ts_key", "_priority"], ascending=[True, False])
        combined = combined.drop_duplicates(subset=["_ts_key"], keep="first")
        combined = combined.drop(columns=["_ts_key"])

    # Log merge stats
    source_counts = combined["_source"].value_counts().to_dict()
    logger.info("Merged %s [%s]: %d rows from %s",
                ticker, interval, len(combined), source_counts)

    # Drop internal columns
    combined = combined.drop(columns=["_source", "_priority"], errors="ignore")

    return _finalise(combined, ticker, interval)


def fill_gaps(
    primary: pd.DataFrame,
    secondary: pd.DataFrame,
    ticker: str = "",
    interval: str = "",
) -> pd.DataFrame:
    """
    Fill gaps in primary dataset using secondary dataset.

    Only fills timestamps not present in primary.
    """
    if primary is None or primary.empty:
        return secondary if secondary is not None else pd.DataFrame()
    if secondary is None or secondary.empty:
        return primary

    primary = primary.copy()
    secondary = secondary.copy()

    primary["datetime"] = pd.to_datetime(primary["datetime"])
    secondary["datetime"] = pd.to_datetime(secondary["datetime"])

    if interval in ("1d", "D", "1w", "W", "1wk"):
        primary["_key"] = primary["datetime"].dt.date
        secondary["_key"] = secondary["datetime"].dt.date
    else:
        primary["_key"] = primary["datetime"].dt.round("s")
        secondary["_key"] = secondary["datetime"].dt.round("s")

    existing_keys = set(primary["_key"])
    new_rows = secondary[~secondary["_key"].isin(existing_keys)]

    primary = primary.drop(columns=["_key"])
    new_rows = new_rows.drop(columns=["_key"])

    if not new_rows.empty:
        logger.info("Gap-fill %s [%s]: added %d rows from secondary source",
                     ticker, interval, len(new_rows))
        combined = pd.concat([primary, new_rows], ignore_index=True)
        return _finalise(combined, ticker, interval)

    return _finalise(primary, ticker, interval)


def _finalise(df: pd.DataFrame, ticker: str, interval: str) -> pd.DataFrame:
    """Sort, deduplicate, and return clean DataFrame."""
    cols = ["datetime", "open", "high", "low", "close", "volume"]
    available = [c for c in cols if c in df.columns]
    df = df[available].copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.drop_duplicates(subset=["datetime"], keep="last")
    df = df.sort_values("datetime").reset_index(drop=True)
    return df
