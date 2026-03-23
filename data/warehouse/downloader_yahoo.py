"""
Yahoo Finance data downloader with chunked fetching for large date ranges.

Features:
    - Daily data: up to 25+ years of history
    - Intraday: 60 days (5m/15m/30m), 730 days (1h)
    - Auto-chunking for large requests
    - Rate limiting and retry logic
    - Returns standardised DataFrame
"""

from __future__ import annotations

import time
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from typing import Optional

from config.logging_config import get_logger
from data.warehouse.warehouse_config import get_source_config

logger = get_logger(__name__)

# yfinance max lookback per interval
_YF_MAX_DAYS = {
    "1m": 7, "2m": 60, "5m": 60, "15m": 60, "30m": 60,
    "1h": 730, "60m": 730,
    "1d": 365 * 25, "1wk": 365 * 25, "1w": 365 * 25,
}

# Safe chunk sizes per interval
_CHUNK_DAYS = {
    "1m": 6, "2m": 55, "5m": 55, "15m": 55, "30m": 55,
    "1h": 700, "60m": 700,
    "1d": 365 * 2, "1wk": 365 * 5, "1w": 365 * 5,
}


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise column names, timezone, and structure."""
    df.columns = [c.lower().split()[0] for c in df.columns]

    if "date" in df.columns:
        df.rename(columns={"date": "datetime"}, inplace=True)
    if df.index.name in ("Datetime", "Date", "datetime", "date"):
        df = df.reset_index()
        df.rename(columns={df.columns[0]: "datetime"}, inplace=True)

    df["datetime"] = pd.to_datetime(df["datetime"])

    # Convert to IST (tz-naive)
    if df["datetime"].dt.tz is not None:
        df["datetime"] = df["datetime"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)

    # Keep only OHLCV columns
    required = ["datetime", "open", "high", "low", "close", "volume"]
    for col in required:
        if col not in df.columns and col != "datetime":
            df[col] = 0

    df = df[required]
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[df["volume"] >= 0]
    df = df.drop_duplicates(subset=["datetime"], keep="last")
    df = df.sort_values("datetime").reset_index(drop=True)

    df.attrs["source"] = "yahoo"
    return df


def fetch_historical(
    ticker: str,
    interval: str = "1d",
    days: Optional[int] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    years: int = 10,
) -> pd.DataFrame:
    """
    Fetch historical OHLCV data from Yahoo Finance with auto-chunking.

    Args:
        ticker:   e.g. RELIANCE.NS, BTC-USD
        interval: 5m, 15m, 1h, 1d
        days:     lookback days (overrides years for intraday)
        start:    ISO date YYYY-MM-DD
        end:      ISO date YYYY-MM-DD
        years:    years of history for daily data (default: 10)

    Returns:
        DataFrame with columns: datetime, open, high, low, close, volume
    """
    cfg = get_source_config("yahoo")
    rate_limit = cfg.get("rate_limit_delay_sec", 0.5)

    max_yf_days = _YF_MAX_DAYS.get(interval, 60)
    chunk_days = _CHUNK_DAYS.get(interval, 365)

    # Determine date range
    if start and end:
        start_dt = datetime.strptime(start, "%Y-%m-%d")
        end_dt = datetime.strptime(end, "%Y-%m-%d")
    else:
        end_dt = datetime.now()
        if days is None:
            days = min(years * 365, max_yf_days)
        else:
            days = min(days, max_yf_days)
        start_dt = end_dt - timedelta(days=days)

    all_dfs = []
    current_start = start_dt

    while current_start < end_dt:
        current_end = min(current_start + timedelta(days=chunk_days), end_dt)

        start_str = current_start.strftime("%Y-%m-%d")
        end_str = current_end.strftime("%Y-%m-%d")

        try:
            tkr = yf.Ticker(ticker)
            df = tkr.history(start=start_str, end=end_str, interval=interval, auto_adjust=True)

            if not df.empty:
                df = _normalise(df)
                all_dfs.append(df)
                logger.debug("Yahoo chunk %s [%s] %s→%s: %d rows",
                             ticker, interval, start_str, end_str, len(df))
        except Exception as exc:
            logger.warning("Yahoo chunk failed %s [%s] %s→%s: %s",
                           ticker, interval, start_str, end_str, exc)

        current_start = current_end
        time.sleep(rate_limit)

    if not all_dfs:
        logger.warning("Yahoo returned no data for %s [%s]", ticker, interval)
        return pd.DataFrame()

    combined = pd.concat(all_dfs, ignore_index=True)
    combined = combined.drop_duplicates(subset=["datetime"], keep="last")
    combined = combined.sort_values("datetime").reset_index(drop=True)
    combined.attrs["source"] = "yahoo"
    combined.attrs["ticker"] = ticker

    logger.info("Yahoo: %s [%s] → %d rows (%s to %s)",
                ticker, interval, len(combined),
                combined["datetime"].min().date(),
                combined["datetime"].max().date())
    return combined
