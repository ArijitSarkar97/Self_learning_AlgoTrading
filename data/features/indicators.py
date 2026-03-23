"""
Technical indicator computation using pandas-ta.

All functions accept a standard OHLCV DataFrame and return a new DataFrame
with indicator columns appended. Each indicator is in its own function for
independent testability.
"""

import pandas as pd
import numpy as np

try:
    import pandas_ta as ta
except ImportError:
    ta = None

from config.logging_config import get_logger

logger = get_logger(__name__)


def _require_ta() -> None:
    if ta is None:
        raise ImportError("pandas-ta is not installed. Run: pip install pandas-ta")


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    _require_ta()
    df = df.copy()
    rsi = ta.rsi(df["close"], length=period)
    df["rsi_14"] = rsi
    return df


def add_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    _require_ta()
    df = df.copy()
    macd_df = ta.macd(df["close"], fast=fast, slow=slow, signal=signal)
    if macd_df is not None and not macd_df.empty:
        df["macd"] = macd_df.iloc[:, 0]        # MACD line
        df["macd_signal"] = macd_df.iloc[:, 2]  # Signal line
        df["macd_hist"] = macd_df.iloc[:, 1]    # Histogram
    return df


def add_bollinger_bands(df: pd.DataFrame, period: int = 20, std: float = 2.0) -> pd.DataFrame:
    _require_ta()
    df = df.copy()
    bb = ta.bbands(df["close"], length=period, std=std)
    if bb is not None and not bb.empty:
        df["bb_lower"] = bb.iloc[:, 0]
        df["bb_mid"] = bb.iloc[:, 1]
        df["bb_upper"] = bb.iloc[:, 2]
    return df


def add_ema(df: pd.DataFrame, periods: list[int] = [9, 21, 50]) -> pd.DataFrame:
    _require_ta()
    df = df.copy()
    for p in periods:
        col = f"ema_{p}"
        ema = ta.ema(df["close"], length=p)
        df[col] = ema
    return df


def add_vwap(df: pd.DataFrame) -> pd.DataFrame:
    """
    VWAP = cumulative(typical_price × volume) / cumulative(volume)
    Resets daily (or per available data window for intraday).
    """
    df = df.copy()
    typical = (df["high"] + df["low"] + df["close"]) / 3
    cum_tp_vol = (typical * df["volume"]).cumsum()
    cum_vol = df["volume"].cumsum()
    df["vwap"] = cum_tp_vol / cum_vol
    return df


def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    _require_ta()
    df = df.copy()
    atr = ta.atr(df["high"], df["low"], df["close"], length=period)
    df["atr_14"] = atr
    return df


def add_volume_ratio(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """volume / rolling-mean(volume, period) — >1.5 means elevated volume."""
    df = df.copy()
    rolling_avg = df["volume"].rolling(period, min_periods=5).mean()
    df["volume_ratio"] = df["volume"] / rolling_avg
    return df


def add_momentum(df: pd.DataFrame, periods: list[int] = [3, 5, 10]) -> pd.DataFrame:
    """N-bar percentage return: (close - close_N) / close_N."""
    df = df.copy()
    for p in periods:
        df[f"mom_{p}"] = df["close"].pct_change(p) * 100
    return df


def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run the full indicator pipeline on an OHLCV DataFrame.
    Returns DataFrame with all indicator columns added.
    Requires at least 50 rows for all indicators to be non-NaN.
    """
    if df.empty or len(df) < 10:
        logger.warning("DataFrame too short (%d rows) for indicator computation", len(df))
        return df

    df = add_rsi(df)
    df = add_macd(df)
    df = add_bollinger_bands(df)
    df = add_ema(df, periods=[9, 21, 50])
    df = add_vwap(df)
    df = add_atr(df)
    df = add_volume_ratio(df)
    df = add_momentum(df, periods=[3, 5, 10])
    return df


def get_feature_columns() -> list[str]:
    """Return the canonical list of feature column names used for ML input."""
    return [
        "rsi_14",
        "macd", "macd_signal", "macd_hist",
        "bb_upper", "bb_mid", "bb_lower",
        "ema_9", "ema_21", "ema_50",
        "vwap",
        "atr_14",
        "volume_ratio",
        "mom_3", "mom_5", "mom_10",
    ]
