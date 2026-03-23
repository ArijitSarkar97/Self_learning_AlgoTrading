"""
Data cleaning pipeline for OHLCV datasets.

Tasks:
    - Remove bad candles (negative prices, zero values)
    - Handle missing values (forward-fill, interpolation)
    - Fix OHLC consistency (High >= Low, etc.)
    - Normalise timezone to IST
    - Remove duplicate timestamps
    - Cap extreme outliers
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from config.logging_config import get_logger
from data.warehouse.warehouse_config import get_cleaning_config

logger = get_logger(__name__)


def clean(
    df: pd.DataFrame,
    ticker: str = "",
    interval: str = "",
) -> pd.DataFrame:
    """
    Full cleaning pipeline for an OHLCV DataFrame.

    Returns cleaned DataFrame. Never modifies the input.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])

    cfg = get_cleaning_config()
    df = df.copy()
    initial_rows = len(df)

    # ── 1. Ensure required columns ──────────────────────────────────────
    required = ["datetime", "open", "high", "low", "close", "volume"]
    for col in required:
        if col not in df.columns:
            if col == "volume":
                df["volume"] = 0
            elif col == "datetime":
                logger.error("Cannot clean %s: no datetime column", ticker)
                return pd.DataFrame(columns=required)

    # ── 2. Parse and normalise datetime ─────────────────────────────────
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    df = df.dropna(subset=["datetime"])

    tz = cfg.get("timezone", "Asia/Kolkata")
    if df["datetime"].dt.tz is not None:
        df["datetime"] = df["datetime"].dt.tz_convert(tz).dt.tz_localize(None)

    # ── 3. Sort and deduplicate ─────────────────────────────────────────
    df = df.sort_values("datetime")
    dupes = df["datetime"].duplicated()
    if dupes.any():
        df = df.drop_duplicates(subset=["datetime"], keep="last")
        logger.debug("%s: removed %d duplicate timestamps", ticker, dupes.sum())

    # ── 4. Remove negative prices ──────────────────────────────────────
    if cfg.get("remove_negative_prices", True):
        price_cols = ["open", "high", "low", "close"]
        mask = (df[price_cols] < 0).any(axis=1)
        if mask.any():
            df = df[~mask]
            logger.debug("%s: removed %d rows with negative prices", ticker, mask.sum())

    # ── 5. Remove zero-volume bars (optional) ──────────────────────────
    if cfg.get("remove_zero_volume", True):
        # Keep zero-volume for daily data (some exchanges report 0 volume)
        if interval not in ("1d", "1w", "1wk", "D", "W"):
            zero_vol = df["volume"] == 0
            if zero_vol.any():
                df = df[~zero_vol]
                logger.debug("%s: removed %d zero-volume bars", ticker, zero_vol.sum())

    # ── 6. Fix OHLC consistency ─────────────────────────────────────────
    if cfg.get("fix_ohlc_consistency", True):
        # Ensure High >= max(Open, Close) and Low <= min(Open, Close)
        df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
        df["low"] = df[["open", "high", "low", "close"]].min(axis=1)

    # ── 7. Handle NaN values ────────────────────────────────────────────
    fill_method = cfg.get("fill_method", "ffill")
    max_gap = cfg.get("max_gap_fill_bars", 5)

    for col in ["open", "high", "low", "close"]:
        if df[col].isna().any():
            if fill_method == "ffill":
                df[col] = df[col].ffill(limit=max_gap)
            elif fill_method == "bfill":
                df[col] = df[col].bfill(limit=max_gap)
            elif fill_method == "interpolate":
                df[col] = df[col].interpolate(method="linear", limit=max_gap)

    # Fill remaining NaN volume with 0
    df["volume"] = df["volume"].fillna(0).astype(float)

    # Drop any rows where price is still NaN
    df = df.dropna(subset=["open", "high", "low", "close"])

    # ── 8. Ensure correct dtypes ────────────────────────────────────────
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["open", "high", "low", "close"])
    df["volume"] = df["volume"].fillna(0)

    # ── 9. Final sort and reset index ───────────────────────────────────
    df = df[required].sort_values("datetime").reset_index(drop=True)

    removed = initial_rows - len(df)
    if removed > 0:
        logger.debug("%s [%s]: cleaned %d → %d rows (removed %d)",
                     ticker, interval, initial_rows, len(df), removed)

    return df
