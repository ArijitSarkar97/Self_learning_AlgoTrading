"""
HybridStrategy — Data Loader
=============================
Fetches OHLCV data from yfinance (historical backtest) or Fyers API (live intraday)
with automatic session-aware filtering.

Supported assets
----------------
- NSE equities  : RELIANCE.NS, NIFTY50.NS, HDFCBANK.NS …
- NSE indices   : ^NSEI (NIFTY 50), ^NSEBANK (BANK NIFTY)
- MCX commodity : CRUDEOIL.MCX, GOLD.MCX …
"""
from __future__ import annotations

import logging
from datetime import datetime, time, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import pytz
import yfinance as yf

logger = logging.getLogger(__name__)
IST = pytz.timezone("Asia/Kolkata")

# ── Trading session definitions (IST) ─────────────────────────────────────────
SESSION_MAP: dict[str, dict] = {
    "equity":    {"start": time(9, 15),  "end": time(15, 30)},
    "commodity": {"start": time(9, 0),   "end": time(23, 30)},
    "crude":     {"start": time(14, 30), "end": time(23, 30)},
}

# Maximum intraday lookback yfinance supports per interval
_YFINANCE_LIMITS = {"1m": 7, "2m": 59, "5m": 59, "15m": 59, "30m": 59, "60m": 729, "90m": 59}


def _session_for_ticker(ticker: str) -> str:
    t = ticker.upper()
    if "CRUDEOIL" in t:
        return "crude"
    if ".MCX" in t:
        return "commodity"
    return "equity"


class DataLoader:
    """
    Unified OHLCV loader for the Hybrid Institutional Strategy.

    Parameters
    ----------
    ticker   : str   Ticker symbol, e.g. "RELIANCE.NS" or "CRUDEOIL.MCX"
    interval : str   Bar interval: "5m" | "15m" | "30m" | "60m"
    days     : int   Lookback calendar days (capped to yfinance limits)
    """

    def __init__(self, ticker: str, interval: str = "15m", days: int = 59) -> None:
        self.ticker   = ticker
        self.interval = interval
        self.days     = min(days, _YFINANCE_LIMITS.get(interval, 59))
        self.session  = _session_for_ticker(ticker)
        self._s_start = SESSION_MAP[self.session]["start"]
        self._s_end   = SESSION_MAP[self.session]["end"]

    # ── Historical via yfinance ───────────────────────────────────────────────

    def load_historical(self, extra_days: int = 0) -> pd.DataFrame:
        """
        Download historical OHLCV from yfinance, apply session filter,
        and return a clean IST-indexed DataFrame.

        Parameters
        ----------
        extra_days : int  Additional days to fetch (for warm-up period).
        """
        total_days = min(self.days + extra_days, _YFINANCE_LIMITS.get(self.interval, 59))
        end_dt  = datetime.now(IST)
        start_dt = end_dt - timedelta(days=total_days)

        logger.info("DataLoader: fetching %s %s  %d days", self.ticker, self.interval, total_days)

        try:
            raw = yf.download(
                self.ticker,
                start=start_dt.strftime("%Y-%m-%d"),
                end=(end_dt + timedelta(days=1)).strftime("%Y-%m-%d"),
                interval=self.interval,
                progress=False,
                auto_adjust=True,
            )
        except Exception as exc:
            logger.error("yfinance download error for %s: %s", self.ticker, exc)
            return pd.DataFrame()

        if raw is None or raw.empty:
            logger.warning("yfinance returned no data for %s", self.ticker)
            return pd.DataFrame()

        df = self._standardise(raw)
        df = self._filter_session(df)
        # Drop the current (incomplete) bar
        if len(df) > 1:
            df = df.iloc[:-1]
        logger.info("DataLoader: loaded %d bars", len(df))
        return df

    def _standardise(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Normalise column names, parse index to IST, drop nulls."""
        df = raw.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [str(c).lower().split()[0] for c in df.columns]
        df.index = pd.to_datetime(df.index)
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC").tz_convert(IST)
        else:
            df.index = df.index.tz_convert(IST)
        needed = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
        df = df[needed].copy()
        df.dropna(inplace=True)
        df.sort_index(inplace=True)
        return df

    def _filter_session(self, df: pd.DataFrame) -> pd.DataFrame:
        """Retain only bars within the configured trading session."""
        if df.empty:
            return df
        t = df.index.time
        return df[(t >= self._s_start) & (t <= self._s_end)]

    # ── Live bars via Fyers (falls back to yfinance) ──────────────────────────

    def load_live_bars(self, n_bars: int = 150) -> pd.DataFrame:
        """
        Fetch recent OHLCV bars for live strategy execution.
        Tries Fyers first, falls back to yfinance if unavailable.
        """
        try:
            from data.ingestion.fyers_fetcher import fetch_historical, to_fyers_symbol
            fsym = to_fyers_symbol(self.ticker)
            bars = fetch_historical(fsym, interval=self.interval, n_bars=n_bars)
            if bars is not None and not bars.empty:
                bars = self._filter_session(bars)
                if len(bars) > 1:
                    bars = bars.iloc[:-1]
                logger.info("DataLoader: live bars via Fyers (%d)", len(bars))
                return bars
        except Exception as exc:
            logger.debug("Fyers live fetch unavailable (%s), using yfinance", exc)

        return self.load_historical()

    def get_live_quote(self) -> dict:
        """Return latest LTP, bid, ask from Fyers."""
        try:
            from data.ingestion.fyers_fetcher import get_quote
            return get_quote(self.ticker)
        except Exception:
            return {}

    # ── Utility ───────────────────────────────────────────────────────────────

    @property
    def is_session_active(self) -> bool:
        """True if current IST time is within the trading session."""
        now = datetime.now(IST).time()
        return self._s_start <= now <= self._s_end

    def split_train_test(
        self, df: pd.DataFrame, train_ratio: float = 0.75
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Time-series aware train/test split (no shuffle)."""
        split = int(len(df) * train_ratio)
        return df.iloc[:split].copy(), df.iloc[split:].copy()
