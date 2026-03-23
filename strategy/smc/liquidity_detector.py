"""
Liquidity Zone Detector

Identifies areas where institutional liquidity exists:
- Previous swing highs/lows (stop-loss clusters)
- Equal highs / equal lows (liquidity pools)
- Range highs/lows
- Liquidity sweeps (fake breakouts that grab stops)
"""

from __future__ import annotations
import pandas as pd
import numpy as np


def detect_liquidity_zones(df: pd.DataFrame, lookback: int = 20,
                           equal_threshold: float = 0.002) -> pd.DataFrame:
    """
    Detect liquidity zones from price action.

    Args:
        df: OHLCV DataFrame
        lookback: Window for detecting zones
        equal_threshold: % tolerance for "equal" highs/lows

    Returns DataFrame with:
        - liq_zone_high: upper liquidity level
        - liq_zone_low: lower liquidity level
        - equal_highs: True if equal highs detected (liquidity pool above)
        - equal_lows: True if equal lows detected (liquidity pool below)
        - near_liq_high: price is within 1% of upper liquidity
        - near_liq_low: price is within 1% of lower liquidity
        - liq_sweep_high: price swept above liquidity then reversed (bear trap)
        - liq_sweep_low: price swept below liquidity then reversed (bull trap)
    """
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    n = len(df)

    liq_high = np.full(n, np.nan)
    liq_low = np.full(n, np.nan)
    eq_highs = np.zeros(n, dtype=bool)
    eq_lows = np.zeros(n, dtype=bool)
    near_high = np.zeros(n, dtype=bool)
    near_low = np.zeros(n, dtype=bool)
    sweep_high = np.zeros(n, dtype=bool)
    sweep_low = np.zeros(n, dtype=bool)

    for i in range(lookback, n):
        window_high = high[i - lookback: i]
        window_low = low[i - lookback: i]

        # Liquidity zones = recent swing highs/lows
        zone_high = np.max(window_high)
        zone_low = np.min(window_low)
        liq_high[i] = zone_high
        liq_low[i] = zone_low

        # Equal highs detection (multiple touches at same level)
        if zone_high > 0:
            touches_high = np.sum(np.abs(window_high - zone_high) / zone_high < equal_threshold)
            eq_highs[i] = touches_high >= 2

        # Equal lows detection
        if zone_low > 0:
            touches_low = np.sum(np.abs(window_low - zone_low) / zone_low < equal_threshold)
            eq_lows[i] = touches_low >= 2

        # Near liquidity zones (within 1%)
        if close[i] > 0 and zone_high > 0:
            near_high[i] = (zone_high - close[i]) / close[i] < 0.01 and close[i] < zone_high
        if close[i] > 0 and zone_low > 0:
            near_low[i] = (close[i] - zone_low) / close[i] < 0.01 and close[i] > zone_low

        # Liquidity sweep detection (price pierces level then reverses)
        if i >= 2:
            # Sweep high: price went above zone_high then closed back below
            if high[i] > zone_high and close[i] < zone_high:
                sweep_high[i] = True
            # Sweep low: price went below zone_low then closed back above
            if low[i] < zone_low and close[i] > zone_low:
                sweep_low[i] = True

    return pd.DataFrame({
        "liq_zone_high": liq_high,
        "liq_zone_low": liq_low,
        "equal_highs": eq_highs,
        "equal_lows": eq_lows,
        "near_liq_high": near_high,
        "near_liq_low": near_low,
        "liq_sweep_high": sweep_high,
        "liq_sweep_low": sweep_low,
    }, index=df.index)


def get_liquidity_proximity(close: pd.Series, liq_high: pd.Series,
                            liq_low: pd.Series) -> pd.DataFrame:
    """
    Calculate how close price is to liquidity zones.
    Returns distance as percentage for use as ML features.
    """
    dist_to_high = (liq_high - close) / (close + 1e-10)
    dist_to_low = (close - liq_low) / (close + 1e-10)
    in_upper_zone = dist_to_high < 0.01  # Within 1% of resistance
    in_lower_zone = dist_to_low < 0.01   # Within 1% of support

    return pd.DataFrame({
        "dist_to_liq_high": dist_to_high,
        "dist_to_liq_low": dist_to_low,
        "in_upper_zone": in_upper_zone,
        "in_lower_zone": in_lower_zone,
    }, index=close.index)
