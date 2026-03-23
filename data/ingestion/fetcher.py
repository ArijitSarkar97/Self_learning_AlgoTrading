"""
Data fetcher for NSE/BSE stocks.

Priority order:
  1. Fyers API  — primary (real-time, accurate NSE/BSE data, requires login)
  2. yfinance   — fallback if Fyers not authenticated or returns empty
  3. Alpha Vantage — fallback for daily data only

yfinance intraday limitations:
  - Max 60 days of history for intervals < 1d
  - Intervals: 1m(7d), 2m/5m/15m/30m/60m/90m (60d), 1h (730d)
"""

import time
import requests
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from typing import Optional

from config.settings import ALPHA_VANTAGE_KEY, INTRADAY_LOOKBACK_DAYS
from config.logging_config import get_logger

logger = get_logger(__name__)


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise column names and add a 'datetime' column."""
    df.columns = [c.lower().split()[0] for c in df.columns]
    if "date" in df.columns:
        df.rename(columns={"date": "datetime"}, inplace=True)
    if df.index.name in ("Datetime", "Date", "datetime", "date"):
        df = df.reset_index()
        df.rename(columns={df.columns[0]: "datetime"}, inplace=True)
    df["datetime"] = pd.to_datetime(df["datetime"])
    # Drop timezone info for uniform storage
    if df["datetime"].dt.tz is not None:
        df["datetime"] = df["datetime"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    df = df[df["volume"] > 0]
    return df.reset_index(drop=True)


def fetch_yfinance(
    ticker: str,
    interval: str = "15m",
    days: Optional[int] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch OHLCV data from Yahoo Finance.

    Args:
        ticker  : e.g. 'RELIANCE.NS'
        interval: yfinance interval string ('5m', '15m', '1d', etc.)
        days    : lookback in days (used if start/end not provided)
        start   : ISO date string 'YYYY-MM-DD'
        end     : ISO date string 'YYYY-MM-DD'

    Returns:
        DataFrame with columns: datetime, open, high, low, close, volume
    """
    if days is None and start is None:
        days = INTRADAY_LOOKBACK_DAYS if interval != "1d" else 365 * 2

    if start is None:
        end_dt = datetime.now()
        start_dt = end_dt - timedelta(days=days)
        start = start_dt.strftime("%Y-%m-%d")
        end = end_dt.strftime("%Y-%m-%d")

    logger.info("Fetching %s [%s] from %s to %s via yfinance", ticker, interval, start, end)

    try:
        tkr = yf.Ticker(ticker)
        df = tkr.history(start=start, end=end, interval=interval, auto_adjust=True)
        if df.empty:
            logger.warning("yfinance returned empty data for %s", ticker)
            return pd.DataFrame()
        return _normalise(df)
    except Exception as exc:
        logger.error("yfinance fetch failed for %s: %s", ticker, exc)
        return pd.DataFrame()


def fetch_alpha_vantage_daily(ticker: str) -> pd.DataFrame:
    """
    Fallback: fetch daily OHLCV from Alpha Vantage (full 20-year history).
    Converts NSE ticker format: RELIANCE.NS → RELIANCE.BSE or use exchange param.
    """
    if not ALPHA_VANTAGE_KEY:
        logger.warning("No Alpha Vantage key configured; skipping fallback.")
        return pd.DataFrame()

    # Alpha Vantage uses BSE exchange for Indian stocks
    symbol = ticker.replace(".NS", ".BSE").replace(".BO", ".BSE")
    url = (
        f"https://www.alphavantage.co/query"
        f"?function=TIME_SERIES_DAILY_ADJUSTED"
        f"&symbol={symbol}"
        f"&outputsize=full"
        f"&apikey={ALPHA_VANTAGE_KEY}"
    )
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        data = resp.json().get("Time Series (Daily)", {})
        if not data:
            logger.warning("Alpha Vantage returned no data for %s", symbol)
            return pd.DataFrame()

        rows = []
        for date_str, vals in data.items():
            rows.append({
                "datetime": date_str,
                "open": float(vals["1. open"]),
                "high": float(vals["2. high"]),
                "low": float(vals["3. low"]),
                "close": float(vals["5. adjusted close"]),
                "volume": int(vals["6. volume"]),
            })
        df = pd.DataFrame(rows)
        df["datetime"] = pd.to_datetime(df["datetime"])
        return df.sort_values("datetime").reset_index(drop=True)
    except Exception as exc:
        logger.error("Alpha Vantage fetch failed for %s: %s", symbol, exc)
        return pd.DataFrame()


def fetch_fyers(
    ticker: str,
    interval: str = "15m",
    days: Optional[int] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch data from Fyers API (primary source for NSE/BSE).
    Returns empty DataFrame if Fyers is not authenticated.
    """
    try:
        from data.ingestion.fyers_fetcher import fetch_historical
        return fetch_historical(ticker, interval=interval, days=days, start=start, end=end)
    except RuntimeError as exc:
        # Not authenticated — silently fall back
        logger.debug("Fyers not authenticated, falling back to yfinance: %s", exc)
        return pd.DataFrame()
    except Exception as exc:
        logger.warning("Fyers fetch failed for %s: %s — falling back to yfinance", ticker, exc)
        return pd.DataFrame()


def fetch_with_fallback(
    ticker: str,
    interval: str = "15m",
    days: Optional[int] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch data using the best available source:
      1. Fyers API (if authenticated)
      2. yfinance (always available, free)
      3. Alpha Vantage (daily data fallback)

    Returns empty DataFrame if all sources fail.
    """
    # Try Fyers first
    df = fetch_fyers(ticker, interval=interval, days=days, start=start, end=end)
    if not df.empty:
        logger.info("Fetched %s from Fyers (%d rows)", ticker, len(df))
        return df

    # Fallback: yfinance
    logger.info("Using yfinance for %s [%s]", ticker, interval)
    df = fetch_yfinance(ticker, interval=interval, days=days, start=start, end=end)

    # Final fallback: Alpha Vantage (daily only)
    if df.empty and interval == "1d":
        logger.info("Trying Alpha Vantage fallback for %s", ticker)
        df = fetch_alpha_vantage_daily(ticker)

    return df


def fetch_multiple(
    tickers: list[str],
    interval: str = "15m",
    days: Optional[int] = None,
    delay_sec: float = 1.0,
) -> dict[str, pd.DataFrame]:
    """Fetch data for a list of tickers with a small delay to avoid rate limits."""
    results = {}
    for ticker in tickers:
        results[ticker] = fetch_with_fallback(ticker, interval=interval, days=days)
        time.sleep(delay_sec)
    return results
