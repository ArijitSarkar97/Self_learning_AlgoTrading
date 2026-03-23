"""
Production-grade Fyers API data downloader.

Features:
    - Authenticated historical OHLCV fetching
    - All timeframes: 1m, 5m, 15m, 1h, 1d
    - Automatic chunking with API limit handling
    - Retry on failure with exponential backoff
    - Returns standardised DataFrame
"""

from __future__ import annotations

import time
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional

from config.logging_config import get_logger
from data.warehouse.warehouse_config import get_source_config

logger = get_logger(__name__)

# Fyers API resolution codes
_RESOLUTION_MAP = {
    "1m": "1", "2m": "2", "5m": "5", "15m": "15", "30m": "30",
    "60m": "60", "1h": "60", "1d": "D", "1w": "W", "1wk": "W",
}

# Max days per API request (Fyers limits)
_CHUNK_DAYS = {
    "1m": 30, "2m": 60, "5m": 60, "15m": 90, "30m": 90,
    "60m": 300, "1h": 300, "1d": 730, "1w": 730, "1wk": 730,
}


def _get_fyers_client():
    """Get authenticated Fyers client."""
    from data.ingestion.fyers_auth import get_fyers_client
    return get_fyers_client()


def _to_fyers_symbol(ticker: str) -> str:
    """Convert yfinance ticker to Fyers symbol format."""
    from data.ingestion.fyers_fetcher import to_fyers_symbol
    return to_fyers_symbol(ticker)


def _normalise_fyers_df(candles: list, ticker: str) -> pd.DataFrame:
    """Convert Fyers API candle list to standardised DataFrame."""
    if not candles:
        return pd.DataFrame()

    df = pd.DataFrame(candles, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s")

    # Convert to IST
    if df["datetime"].dt.tz is None:
        df["datetime"] = df["datetime"].dt.tz_localize("UTC").dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)

    df = df[["datetime", "open", "high", "low", "close", "volume"]]
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[df["volume"] >= 0]
    df = df.drop_duplicates(subset=["datetime"], keep="last")
    df = df.sort_values("datetime").reset_index(drop=True)

    # Add source metadata
    df.attrs["source"] = "fyers"
    df.attrs["ticker"] = ticker
    return df


def fetch_historical(
    ticker: str,
    interval: str = "15m",
    days: Optional[int] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch historical OHLCV data from Fyers API with auto-chunking.

    Args:
        ticker:   yfinance-style ticker (e.g. RELIANCE.NS)
        interval: candle interval (1m, 5m, 15m, 1h, 1d)
        days:     lookback in days
        start:    ISO date string YYYY-MM-DD
        end:      ISO date string YYYY-MM-DD

    Returns:
        DataFrame with columns: datetime, open, high, low, close, volume
    """
    cfg = get_source_config("fyers")
    max_retries = cfg.get("max_retries", 3)
    retry_delay = cfg.get("retry_delay_sec", 2.0)
    chunk_delay = cfg.get("chunk_delay_sec", 0.3)

    try:
        fyers = _get_fyers_client()
    except Exception as exc:
        logger.debug("Fyers not authenticated: %s", exc)
        return pd.DataFrame()

    symbol = _to_fyers_symbol(ticker)
    resolution = _RESOLUTION_MAP.get(interval, interval)
    chunk_days = _CHUNK_DAYS.get(interval, 90)

    # Determine date range
    if start and end:
        start_dt = datetime.strptime(start, "%Y-%m-%d")
        end_dt = datetime.strptime(end, "%Y-%m-%d")
    else:
        end_dt = datetime.now()
        if days is None:
            days = chunk_days * 2
        start_dt = end_dt - timedelta(days=days)

    all_candles = []
    current_start = start_dt

    while current_start < end_dt:
        current_end = min(current_start + timedelta(days=chunk_days), end_dt)

        range_from = current_start.strftime("%Y-%m-%d")
        range_to = current_end.strftime("%Y-%m-%d")

        for attempt in range(max_retries):
            try:
                data = {
                    "symbol": symbol,
                    "resolution": resolution,
                    "date_format": "0",
                    "range_from": range_from,
                    "range_to": range_to,
                    "cont_flag": "1",
                }

                response = fyers.history(data=data)

                if response.get("s") == "ok" and response.get("candles"):
                    candles = response["candles"]
                    all_candles.extend(candles)
                    logger.debug("Fyers chunk %s → %s: %d candles", range_from, range_to, len(candles))
                    break
                elif response.get("s") == "error":
                    logger.warning("Fyers API error for %s: %s", ticker, response.get("message", "unknown"))
                    break
                else:
                    logger.debug("Fyers returned no data for %s [%s → %s]", ticker, range_from, range_to)
                    break

            except Exception as exc:
                if attempt < max_retries - 1:
                    wait = retry_delay * (2 ** attempt)
                    logger.warning("Fyers retry %d/%d for %s: %s (wait %.1fs)",
                                   attempt + 1, max_retries, ticker, exc, wait)
                    time.sleep(wait)
                else:
                    logger.error("Fyers failed after %d retries for %s: %s", max_retries, ticker, exc)

        current_start = current_end
        time.sleep(chunk_delay)

    df = _normalise_fyers_df(all_candles, ticker)
    logger.info("Fyers: %s [%s] → %d rows (%s to %s)",
                ticker, interval, len(df),
                df["datetime"].min().date() if not df.empty else "N/A",
                df["datetime"].max().date() if not df.empty else "N/A")
    return df
