"""
Smart Trailing Stop Methods — ATR-based, Chandelier Exit, Parabolic SAR.

Each method returns the current trailing stop level given price history.
The optimizer can pick the best method per stock.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional
from config.logging_config import get_logger

logger = get_logger(__name__)


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute Average True Range."""
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def atr_trailing_stop(
    df: pd.DataFrame,
    direction: str = "BUY",
    multiplier: float = 2.0,
    atr_period: int = 14,
) -> dict:
    """
    ATR-based trailing stop. Adapts to volatility.

    For BUY: trail = highest_close - multiplier * ATR
    For SELL: trail = lowest_close + multiplier * ATR
    """
    atr = compute_atr(df, atr_period)
    close = df["close"]

    if direction == "BUY":
        running_high = close.cummax()
        trail = running_high - multiplier * atr
        trail = trail.cummax()  # Trail only moves up
        current_trail = float(trail.iloc[-1]) if not pd.isna(trail.iloc[-1]) else 0
        triggered = float(close.iloc[-1]) <= current_trail
    else:
        running_low = close.cummin()
        trail = running_low + multiplier * atr
        trail = trail.cummin()  # Trail only moves down
        current_trail = float(trail.iloc[-1]) if not pd.isna(trail.iloc[-1]) else 0
        triggered = float(close.iloc[-1]) >= current_trail

    return {
        "method": "ATR",
        "trail_level": round(current_trail, 2),
        "current_price": round(float(close.iloc[-1]), 2),
        "atr": round(float(atr.iloc[-1]), 2) if not pd.isna(atr.iloc[-1]) else 0,
        "multiplier": multiplier,
        "triggered": triggered,
        "series": trail.round(2).tolist(),
    }


def chandelier_exit(
    df: pd.DataFrame,
    direction: str = "BUY",
    period: int = 22,
    multiplier: float = 3.0,
) -> dict:
    """
    Chandelier Exit — trails from the highest high (buy) or lowest low (sell).

    BUY:  trail = highest_high(period) - multiplier * ATR
    SELL: trail = lowest_low(period) + multiplier * ATR
    """
    atr = compute_atr(df, period)
    high = df["high"]
    low = df["low"]
    close = df["close"]

    if direction == "BUY":
        highest = high.rolling(period).max()
        trail = highest - multiplier * atr
        trail = trail.cummax()
        current_trail = float(trail.iloc[-1]) if not pd.isna(trail.iloc[-1]) else 0
        triggered = float(close.iloc[-1]) <= current_trail
    else:
        lowest = low.rolling(period).min()
        trail = lowest + multiplier * atr
        trail = trail.cummin()
        current_trail = float(trail.iloc[-1]) if not pd.isna(trail.iloc[-1]) else 0
        triggered = float(close.iloc[-1]) >= current_trail

    return {
        "method": "Chandelier",
        "trail_level": round(current_trail, 2),
        "current_price": round(float(close.iloc[-1]), 2),
        "atr": round(float(atr.iloc[-1]), 2) if not pd.isna(atr.iloc[-1]) else 0,
        "multiplier": multiplier,
        "period": period,
        "triggered": triggered,
        "series": trail.round(2).tolist(),
    }


def parabolic_sar(
    df: pd.DataFrame,
    af_start: float = 0.02,
    af_step: float = 0.02,
    af_max: float = 0.20,
) -> dict:
    """
    Parabolic SAR — acceleration-based trailing stop.
    Classic Wilder indicator that flips between long and short.
    """
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    n = len(close)

    if n < 5:
        return {"method": "Parabolic SAR", "trail_level": 0, "triggered": False, "series": []}

    sar = np.zeros(n)
    ep = np.zeros(n)  # Extreme point
    af = np.zeros(n)
    trend = np.ones(n)  # 1 = long, -1 = short

    # Initialize
    sar[0] = low[0]
    ep[0] = high[0]
    af[0] = af_start
    trend[0] = 1

    for i in range(1, n):
        # Calculate SAR
        sar[i] = sar[i - 1] + af[i - 1] * (ep[i - 1] - sar[i - 1])

        if trend[i - 1] == 1:  # Long
            sar[i] = min(sar[i], low[i - 1])
            if i >= 2:
                sar[i] = min(sar[i], low[i - 2])

            if low[i] < sar[i]:
                # Flip to short
                trend[i] = -1
                sar[i] = ep[i - 1]
                ep[i] = low[i]
                af[i] = af_start
            else:
                trend[i] = 1
                if high[i] > ep[i - 1]:
                    ep[i] = high[i]
                    af[i] = min(af[i - 1] + af_step, af_max)
                else:
                    ep[i] = ep[i - 1]
                    af[i] = af[i - 1]
        else:  # Short
            sar[i] = max(sar[i], high[i - 1])
            if i >= 2:
                sar[i] = max(sar[i], high[i - 2])

            if high[i] > sar[i]:
                # Flip to long
                trend[i] = 1
                sar[i] = ep[i - 1]
                ep[i] = high[i]
                af[i] = af_start
            else:
                trend[i] = -1
                if low[i] < ep[i - 1]:
                    ep[i] = low[i]
                    af[i] = min(af[i - 1] + af_step, af_max)
                else:
                    ep[i] = ep[i - 1]
                    af[i] = af[i - 1]

    current_sar = round(float(sar[-1]), 2)
    current_trend = "LONG" if trend[-1] == 1 else "SHORT"
    triggered = (trend[-1] == 1 and close[-1] < sar[-1]) or (trend[-1] == -1 and close[-1] > sar[-1])

    return {
        "method": "Parabolic SAR",
        "trail_level": current_sar,
        "current_price": round(float(close[-1]), 2),
        "trend": current_trend,
        "af_current": round(float(af[-1]), 4),
        "triggered": bool(triggered),
        "series": [round(float(x), 2) for x in sar],
    }


def best_trailing_stop(
    df: pd.DataFrame,
    direction: str = "BUY",
    entry_price: float = 0,
) -> dict:
    """
    Evaluate all trailing stop methods and pick the best one.
    Best = tightest stop that hasn't been triggered yet (preserves most profit).
    """
    methods = [
        atr_trailing_stop(df, direction, multiplier=2.0),
        atr_trailing_stop(df, direction, multiplier=3.0),
        chandelier_exit(df, direction),
        parabolic_sar(df),
    ]

    # Filter to non-triggered stops
    active = [m for m in methods if not m["triggered"]]

    if not active:
        # All triggered — return the one that triggered last (closest to current price)
        if direction == "BUY":
            best = max(methods, key=lambda m: m["trail_level"])
        else:
            best = min(methods, key=lambda m: m["trail_level"])
        best["all_triggered"] = True
        return best

    # For BUY, pick the highest (tightest) stop
    if direction == "BUY":
        best = max(active, key=lambda m: m["trail_level"])
    else:
        best = min(active, key=lambda m: m["trail_level"])

    best["all_triggered"] = False
    best["alternatives"] = [
        {"method": m["method"], "trail_level": m["trail_level"], "triggered": m["triggered"]}
        for m in methods
    ]
    return best
