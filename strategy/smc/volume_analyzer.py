"""
Volume Analyzer for Smart Money Detection

Detects institutional activity through:
- Volume spikes (above average)
- Volume delta (buying vs selling pressure)
- Volume trend (accumulation / distribution phases)
- Volume confirmation of breakouts
"""

from __future__ import annotations
import pandas as pd
import numpy as np


def analyze_volume(df: pd.DataFrame, lookback: int = 20,
                   spike_mult: float = 1.5) -> pd.DataFrame:
    """
    Comprehensive volume analysis.

    Args:
        df: OHLCV DataFrame
        lookback: Period for volume moving average
        spike_mult: Multiplier for volume spike detection

    Returns DataFrame with:
        - vol_ma: Volume moving average
        - vol_ratio: Current volume / average volume
        - vol_spike: True if volume > spike_mult * average
        - vol_delta: Approximate buying vs selling pressure
        - vol_delta_ma: Smoothed delta (trend of buying/selling)
        - vol_trend: 1 = increasing volume trend, -1 = decreasing
        - strong_bull_vol: High volume + bullish candle
        - strong_bear_vol: High volume + bearish candle
        - weak_breakout: Price moved but volume is low (fake move)
    """
    close = df["close"].values
    open_ = df["open"].values
    high = df["high"].values
    low = df["low"].values
    volume = df["volume"].values

    vol_series = df["volume"]
    close_series = df["close"]

    # Volume moving average
    vol_ma = vol_series.rolling(lookback).mean()
    vol_ratio = vol_series / (vol_ma + 1e-10)
    vol_spike = vol_series > vol_ma * spike_mult

    # Volume delta approximation
    # Positive delta = more buying, Negative = more selling
    # Method: (close - open) / (high - low) * volume
    bar_range = pd.Series(high - low, index=df.index)
    bar_range = bar_range.replace(0, 1e-10)
    close_position = (pd.Series(close, index=df.index) - pd.Series(open_, index=df.index)) / bar_range
    vol_delta = close_position * vol_series
    vol_delta_ma = vol_delta.rolling(lookback).mean()

    # Volume trend (is volume increasing or decreasing?)
    vol_ema_fast = vol_series.ewm(span=max(lookback // 2, 3), adjust=False).mean()
    vol_ema_slow = vol_series.ewm(span=lookback, adjust=False).mean()
    vol_trend = pd.Series(np.where(vol_ema_fast > vol_ema_slow, 1, -1), index=df.index)

    # Candle direction
    bullish_candle = pd.Series(close > open_, index=df.index)
    bearish_candle = pd.Series(close < open_, index=df.index)

    # Strong volume + direction
    strong_bull = vol_spike & bullish_candle
    strong_bear = vol_spike & bearish_candle

    # Weak breakout detection: price moved significantly but volume is low
    price_change = close_series.pct_change().abs()
    atr_proxy = pd.Series(high - low, index=df.index).rolling(lookback).mean()
    big_move = price_change > price_change.rolling(lookback).quantile(0.75)
    low_vol = vol_series < vol_ma * 0.8
    weak_breakout = big_move & low_vol

    return pd.DataFrame({
        "vol_ma": vol_ma,
        "vol_ratio": vol_ratio,
        "vol_spike": vol_spike,
        "vol_delta": vol_delta,
        "vol_delta_ma": vol_delta_ma,
        "vol_trend": vol_trend,
        "strong_bull_vol": strong_bull,
        "strong_bear_vol": strong_bear,
        "weak_breakout": weak_breakout,
    }, index=df.index)
