"""
Fyers API data fetcher — historical candles and real-time quotes.

Symbol format for Fyers API:
  NSE equity  : NSE:RELIANCE-EQ         (yfinance: RELIANCE.NS)
  BSE equity  : BSE:RELIANCE-EQ         (yfinance: RELIANCE.BO)
  NSE index   : NSE:NIFTY50-INDEX
  MCX futures : MCX:CRUDEOIL25MARFUT    (use MCX suffix .MCX or full symbol)
  MCX futures : MCX:GOLD25APRFUT

MCX commodity ticker convention (internal):
  CRUDEOIL.MCX  -> resolved to current active contract via get_mcx_symbol()
  GOLD.MCX, SILVER.MCX, NATURALGAS.MCX, COPPER.MCX, ZINC.MCX

Resolution codes:
  "1"  -> 1-minute
  "5"  -> 5-minute
  "15" -> 15-minute
  "60" -> 1-hour
  "D"  -> daily
  "W"  -> weekly
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
import pytz

from config.logging_config import get_logger
from data.ingestion.fyers_auth import get_fyers_client

logger = get_logger(__name__)
IST = pytz.timezone("Asia/Kolkata")


# ── Symbol conversion ────────────────────────────────────────────────────────

def get_mcx_active_contract(commodity: str) -> str:
    """
    Return the current active MCX futures contract symbol for a commodity.
    Uses the nearest expiry month that is still active.

    Args:
        commodity: e.g. 'CRUDEOIL', 'GOLD', 'SILVER', 'NATURALGAS'

    Returns:
        Fyers symbol like 'MCX:CRUDEOIL25MARFUT'
    """
    from datetime import datetime
    now = datetime.now(IST)

    # MCX monthly expiry is typically the last Tuesday/Thursday of the month.
    # For simplicity, use current month; if past 20th, use next month.
    month_names = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
                   "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]

    if now.day >= 20:
        # Shift to next month
        if now.month == 12:
            month = month_names[0]
            year = str(now.year + 1)[2:]
        else:
            month = month_names[now.month]
            year = str(now.year)[2:]
    else:
        month = month_names[now.month - 1]
        year = str(now.year)[2:]

    return f"MCX:{commodity}{year}{month}FUT"


def to_fyers_symbol(ticker: str) -> str:
    """
    Convert ticker to Fyers symbol format.

    RELIANCE.NS      -> NSE:RELIANCE-EQ
    RELIANCE.BO      -> BSE:RELIANCE-EQ
    NIFTY50.NS       -> NSE:NIFTY50-INDEX
    CRUDEOIL.MCX     -> MCX:CRUDEOIL25MARFUT  (active contract)
    MCX:GOLD25APRFUT -> MCX:GOLD25APRFUT  (pass-through)
    """
    # Pass-through: already in Fyers format
    if ":" in ticker:
        return ticker

    SPECIAL = {
        "^NSEI": "NSE:NIFTY50-INDEX",
        "^NSEBANK": "NSE:NIFTYBANK-INDEX",
        "NIFTY50.NS": "NSE:NIFTY50-INDEX",
        "BANKNIFTY.NS": "NSE:NIFTYBANK-INDEX",
    }
    if ticker in SPECIAL:
        return SPECIAL[ticker]

    # MCX commodities
    if ticker.endswith(".MCX"):
        commodity = ticker[:-4].upper()
        return get_mcx_active_contract(commodity)

    if ticker.endswith(".NS"):
        exchange = "NSE"
        symbol = ticker[:-3]
    elif ticker.endswith(".BO"):
        exchange = "BSE"
        symbol = ticker[:-3]
    else:
        # Assume NSE if no suffix
        exchange = "NSE"
        symbol = ticker

    return f"{exchange}:{symbol}-EQ"


def is_commodity(ticker: str) -> bool:
    """Return True if the ticker is a commodity (MCX) instrument."""
    return ticker.endswith(".MCX") or ticker.startswith("MCX:")


def to_yfinance_ticker(fyers_symbol: str) -> str:
    """
    Convert Fyers symbol back to yfinance-style ticker.
    NSE:RELIANCE-EQ -> RELIANCE.NS
    """
    if ":" not in fyers_symbol:
        return fyers_symbol
    exchange, rest = fyers_symbol.split(":", 1)
    symbol = rest.replace("-EQ", "").replace("-INDEX", "")
    suffix = ".NS" if exchange == "NSE" else ".BO"
    return f"{symbol}{suffix}"


def _interval_to_resolution(interval: str) -> str:
    """Convert yfinance interval string to Fyers resolution code."""
    mapping = {
        "1m": "1", "2m": "2", "3m": "3", "5m": "5",
        "10m": "10", "15m": "15", "20m": "20", "30m": "30",
        "60m": "60", "1h": "60", "90m": "90",
        "1d": "D", "1w": "W", "1M": "M",
    }
    return mapping.get(interval, "15")


def _to_unix(dt_str: str) -> int:
    """Convert date string 'YYYY-MM-DD' to Unix timestamp (IST midnight)."""
    dt = datetime.strptime(dt_str, "%Y-%m-%d")
    dt_ist = IST.localize(dt)
    return int(dt_ist.timestamp())


# ── Historical data ──────────────────────────────────────────────────────────

def _fetch_single_chunk(
    fyers,
    fyers_symbol: str,
    resolution: str,
    range_from: str,
    range_to: str,
) -> pd.DataFrame:
    """Fetch a single chunk of historical data from Fyers."""
    response = fyers.history(data={
        "symbol": fyers_symbol,
        "resolution": resolution,
        "date_format": "0",
        "range_from": range_from,
        "range_to": range_to,
        "cont_flag": "1",
    })

    if response.get("s") != "ok" or not response.get("candles"):
        return pd.DataFrame()

    df = pd.DataFrame(
        response["candles"],
        columns=["datetime", "open", "high", "low", "close", "volume"],
    )
    df["datetime"] = pd.to_datetime(df["datetime"], unit="s", utc=True).dt.tz_convert(IST).dt.tz_localize(None)
    df = df[df["volume"] > 0].reset_index(drop=True)
    return df


def fetch_historical(
    ticker: str,
    interval: str = "15m",
    days: Optional[int] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch historical OHLCV candles from Fyers API.
    Automatically chunks large date ranges to stay within API limits.

    Fyers API limits per request:
      - Intraday (1m-30m): ~100 days
      - Hourly: ~365 days
      - Daily: ~3 years (we chunk for 5+ years)

    Args:
        ticker  : yfinance-style ticker (RELIANCE.NS) or Fyers symbol (NSE:RELIANCE-EQ)
        interval: yfinance interval string ('5m', '15m', '1d', etc.)
        days    : lookback window in days
        start   : start date 'YYYY-MM-DD'
        end     : end date 'YYYY-MM-DD'

    Returns:
        DataFrame with columns: datetime, open, high, low, close, volume
    """
    fyers_symbol = ticker if ":" in ticker else to_fyers_symbol(ticker)
    resolution = _interval_to_resolution(interval)

    if end is None:
        end_dt = datetime.now(IST)
        end = end_dt.strftime("%Y-%m-%d")

    if start is None:
        days = days or 59
        start = (datetime.now(IST) - timedelta(days=days)).strftime("%Y-%m-%d")

    # Determine chunk size based on interval
    is_daily = resolution in ("D", "W", "M")
    is_hourly = resolution == "60"
    if is_daily:
        chunk_days = 365 * 2  # 2 years per chunk for daily
    elif is_hourly:
        chunk_days = 300
    else:
        chunk_days = 90  # intraday: ~3 months per chunk

    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")
    total_days = (end_dt - start_dt).days

    logger.info(
        "Fyers history: %s [%s] %s -> %s (%d days, chunk=%d)",
        fyers_symbol, interval, start, end, total_days, chunk_days
    )

    try:
        fyers = get_fyers_client()

        if total_days <= chunk_days:
            # Single request
            range_from = str(_to_unix(start))
            range_to = str(_to_unix(end) + 86400)
            df = _fetch_single_chunk(fyers, fyers_symbol, resolution, range_from, range_to)
            if not df.empty:
                logger.info("Fyers returned %d candles for %s", len(df), fyers_symbol)
            return df

        # Chunked fetching for large ranges
        all_chunks = []
        chunk_start = start_dt
        chunk_num = 0

        while chunk_start < end_dt:
            chunk_end = min(chunk_start + timedelta(days=chunk_days), end_dt)
            cs = chunk_start.strftime("%Y-%m-%d")
            ce = chunk_end.strftime("%Y-%m-%d")

            range_from = str(_to_unix(cs))
            range_to = str(_to_unix(ce) + 86400)

            chunk_num += 1
            logger.info("  Chunk %d: %s -> %s", chunk_num, cs, ce)

            df_chunk = _fetch_single_chunk(fyers, fyers_symbol, resolution, range_from, range_to)
            if not df_chunk.empty:
                all_chunks.append(df_chunk)
                logger.info("    -> %d candles", len(df_chunk))

            chunk_start = chunk_end + timedelta(days=1)

            # Small delay between chunks to avoid rate limiting
            import time as _time
            _time.sleep(0.3)

        if not all_chunks:
            logger.warning("Fyers returned no data across all chunks for %s", fyers_symbol)
            return pd.DataFrame()

        df = pd.concat(all_chunks, ignore_index=True)
        df = df.drop_duplicates(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)
        logger.info("Fyers total: %d candles for %s across %d chunks", len(df), fyers_symbol, chunk_num)
        return df

    except Exception as exc:
        logger.error("Fyers history fetch failed for %s: %s", fyers_symbol, exc)
        return pd.DataFrame()


# ── Real-time quotes ─────────────────────────────────────────────────────────

def get_quote(ticker: str) -> dict:
    """
    Get the latest real-time quote for a single ticker.

    Returns dict with: ltp, open, high, low, close, volume,
                       change_pct, bid, ask, symbol
    Returns empty dict on failure.
    """
    fyers_symbol = ticker if ":" in ticker else to_fyers_symbol(ticker)

    try:
        fyers = get_fyers_client()
        response = fyers.quotes(data={"symbols": fyers_symbol})

        if response.get("s") != "ok" or not response.get("d"):
            logger.warning("Fyers quote empty for %s: %s", fyers_symbol, response)
            return {}

        q = response["d"][0]["v"]
        return {
            "symbol": fyers_symbol,
            "ticker": ticker,
            "ltp": float(q.get("lp", 0)),
            "open": float(q.get("open_price", 0)),
            "high": float(q.get("high_price", 0)),
            "low": float(q.get("low_price", 0)),
            "close": float(q.get("prev_close_price", 0)),
            "volume": int(q.get("volume", 0)),
            "change_pct": float(q.get("ch", 0)),
            "bid": float(q.get("bid", 0)),
            "ask": float(q.get("ask", 0)),
        }
    except Exception as exc:
        logger.error("Fyers quote failed for %s: %s", fyers_symbol, exc)
        return {}


def get_quotes_bulk(tickers: list[str]) -> dict[str, dict]:
    """
    Get real-time quotes for multiple tickers in one API call.

    Returns dict mapping ticker -> quote dict.
    """
    if not tickers:
        return {}

    fyers_symbols = {t: (t if ":" in t else to_fyers_symbol(t)) for t in tickers}
    symbols_csv = ",".join(fyers_symbols.values())

    try:
        fyers = get_fyers_client()
        response = fyers.quotes(data={"symbols": symbols_csv})

        if response.get("s") != "ok" or not response.get("d"):
            logger.warning("Fyers bulk quotes failed: %s", response)
            return {}

        results = {}
        for item in response["d"]:
            fsym = item.get("n", "")
            q = item.get("v", {})
            # Reverse map: find original ticker
            orig = next((t for t, fs in fyers_symbols.items() if fs == fsym), fsym)
            results[orig] = {
                "symbol": fsym,
                "ticker": orig,
                "ltp": float(q.get("lp", 0)),
                "open": float(q.get("open_price", 0)),
                "high": float(q.get("high_price", 0)),
                "low": float(q.get("low_price", 0)),
                "close": float(q.get("prev_close_price", 0)),
                "volume": int(q.get("volume", 0)),
                "change_pct": float(q.get("ch", 0)),
            }
        return results

    except Exception as exc:
        logger.error("Fyers bulk quotes failed: %s", exc)
        return {}


# ── Account info ─────────────────────────────────────────────────────────────

def get_profile() -> dict:
    """Return the Fyers account profile."""
    try:
        fyers = get_fyers_client()
        return fyers.get_profile()
    except Exception as exc:
        logger.error("get_profile failed: %s", exc)
        return {}


def get_funds() -> dict:
    """Return available funds / margin info."""
    try:
        fyers = get_fyers_client()
        return fyers.funds()
    except Exception as exc:
        logger.error("get_funds failed: %s", exc)
        return {}


def get_positions() -> dict:
    """Return current open intraday positions."""
    try:
        fyers = get_fyers_client()
        return fyers.positions()
    except Exception as exc:
        logger.error("get_positions failed: %s", exc)
        return {}


def get_holdings() -> dict:
    """Return delivery holdings."""
    try:
        fyers = get_fyers_client()
        return fyers.holdings()
    except Exception as exc:
        logger.error("get_holdings failed: %s", exc)
        return {}
