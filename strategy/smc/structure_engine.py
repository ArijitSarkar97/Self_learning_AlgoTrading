"""
Market Structure Engine — BOS / CHOCH Detection

Detects swing highs/lows, tracks trend via HH/HL/LH/LL,
and identifies Break of Structure (BOS) and Change of Character (CHOCH).

BOS  = trend continuation (break of previous swing in trend direction)
CHOCH = trend reversal (break of structure against the current trend)
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from typing import List, Tuple, Optional


def detect_swing_points(df: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """
    Detect swing highs and swing lows using a rolling window.

    A swing high: bar whose high is the highest in ±lookback bars
    A swing low:  bar whose low is the lowest in ±lookback bars

    Returns DataFrame with columns: swing_high, swing_low, swing_high_price, swing_low_price
    """
    high = df["high"].values
    low = df["low"].values
    n = len(df)

    swing_high = np.zeros(n, dtype=bool)
    swing_low = np.zeros(n, dtype=bool)
    swing_high_price = np.full(n, np.nan)
    swing_low_price = np.full(n, np.nan)

    for i in range(lookback, n - lookback):
        # Check if this bar's high is the max in the window
        window_high = high[i - lookback: i + lookback + 1]
        if high[i] == np.max(window_high) and np.sum(window_high == high[i]) == 1:
            swing_high[i] = True
            swing_high_price[i] = high[i]

        # Check if this bar's low is the min in the window
        window_low = low[i - lookback: i + lookback + 1]
        if low[i] == np.min(window_low) and np.sum(window_low == low[i]) == 1:
            swing_low[i] = True
            swing_low_price[i] = low[i]

    return pd.DataFrame({
        "swing_high": swing_high,
        "swing_low": swing_low,
        "swing_high_price": swing_high_price,
        "swing_low_price": swing_low_price,
    }, index=df.index)


def classify_structure(df: pd.DataFrame, swings: pd.DataFrame) -> pd.DataFrame:
    """
    Classify market structure: HH, HL, LH, LL, trend direction,
    and detect BOS / CHOCH events.

    Returns DataFrame with columns:
      - structure: 'HH', 'HL', 'LH', 'LL', or ''
      - trend: 1 (uptrend), -1 (downtrend), 0 (undefined)
      - bos: 1 (bullish BOS), -1 (bearish BOS), 0 (none)
      - choch: 1 (bullish CHOCH), -1 (bearish CHOCH), 0 (none)
      - last_swing_high: price of most recent swing high
      - last_swing_low: price of most recent swing low
    """
    n = len(df)
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values

    structure = [""] * n
    trend = np.zeros(n, dtype=int)
    bos = np.zeros(n, dtype=int)
    choch = np.zeros(n, dtype=int)
    last_sh = np.full(n, np.nan)
    last_sl = np.full(n, np.nan)

    # Track swing history
    prev_swing_high = np.nan
    prev_swing_low = np.nan
    prev_prev_sh = np.nan
    prev_prev_sl = np.nan
    current_trend = 0  # 0=undefined, 1=up, -1=down

    sh_prices = swings["swing_high_price"].values
    sl_prices = swings["swing_low_price"].values
    is_sh = swings["swing_high"].values
    is_sl = swings["swing_low"].values

    for i in range(n):
        # Update swing high tracking
        if is_sh[i] and not np.isnan(sh_prices[i]):
            prev_prev_sh = prev_swing_high
            prev_swing_high = sh_prices[i]

            if not np.isnan(prev_prev_sh):
                if prev_swing_high > prev_prev_sh:
                    structure[i] = "HH"
                else:
                    structure[i] = "LH"

        # Update swing low tracking
        if is_sl[i] and not np.isnan(sl_prices[i]):
            prev_prev_sl = prev_swing_low
            prev_swing_low = sl_prices[i]

            if not np.isnan(prev_prev_sl):
                if prev_swing_low > prev_prev_sl:
                    structure[i] = "HL"
                else:
                    structure[i] = "LL"

        last_sh[i] = prev_swing_high
        last_sl[i] = prev_swing_low

        # ── BOS Detection ──
        # Bullish BOS: price breaks above previous swing high (in uptrend)
        if not np.isnan(prev_swing_high) and close[i] > prev_swing_high:
            if current_trend == 1:
                bos[i] = 1  # Bullish BOS (continuation)
            elif current_trend == -1:
                choch[i] = 1  # Bullish CHOCH (reversal from downtrend)
                current_trend = 1

        # Bearish BOS: price breaks below previous swing low (in downtrend)
        if not np.isnan(prev_swing_low) and close[i] < prev_swing_low:
            if current_trend == -1:
                bos[i] = -1  # Bearish BOS (continuation)
            elif current_trend == 1:
                choch[i] = -1  # Bearish CHOCH (reversal from uptrend)
                current_trend = -1

        # Determine trend from structure
        if structure[i] in ("HH", "HL"):
            current_trend = 1
        elif structure[i] in ("LH", "LL"):
            current_trend = -1

        trend[i] = current_trend

    return pd.DataFrame({
        "structure": structure,
        "trend": trend,
        "bos": bos,
        "choch": choch,
        "last_swing_high": last_sh,
        "last_swing_low": last_sl,
    }, index=df.index)


def get_structure_signals(df: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """
    Full pipeline: detect swings → classify structure → return combined DataFrame.
    """
    swings = detect_swing_points(df, lookback=lookback)
    struct = classify_structure(df, swings)
    return pd.concat([swings, struct], axis=1)
