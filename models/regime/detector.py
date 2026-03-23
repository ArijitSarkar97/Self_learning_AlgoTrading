"""
Market Regime Detection — identifies trending, ranging, or volatile regimes.
Uses a combination of:
  - ADX for trend strength
  - Bollinger Band width for volatility
  - Price position relative to moving averages
  - Returns clustering (K-means or rule-based)

Switches strategy weights based on detected regime.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional
from config.logging_config import get_logger

logger = get_logger(__name__)

# Regime types
TRENDING_UP = "TRENDING_UP"
TRENDING_DOWN = "TRENDING_DOWN"
RANGING = "RANGING"
VOLATILE = "VOLATILE"
BREAKOUT = "BREAKOUT"

# Strategy weight profiles per regime
REGIME_WEIGHTS = {
    TRENDING_UP: {
        "momentum": 1.5, "ema_crossover": 1.3, "supertrend": 1.4,
        "mean_reversion": 0.3, "bollinger": 0.5, "rsi_reversal": 0.4,
    },
    TRENDING_DOWN: {
        "momentum": 1.4, "ema_crossover": 1.3, "supertrend": 1.4,
        "mean_reversion": 0.3, "bollinger": 0.5, "rsi_reversal": 0.5,
    },
    RANGING: {
        "momentum": 0.4, "ema_crossover": 0.5, "supertrend": 0.4,
        "mean_reversion": 1.5, "bollinger": 1.4, "rsi_reversal": 1.3,
    },
    VOLATILE: {
        "momentum": 0.6, "ema_crossover": 0.5, "supertrend": 0.7,
        "mean_reversion": 0.8, "bollinger": 1.2, "rsi_reversal": 0.6,
    },
    BREAKOUT: {
        "momentum": 1.3, "ema_crossover": 1.0, "supertrend": 1.2,
        "mean_reversion": 0.4, "bollinger": 1.0, "rsi_reversal": 0.5,
    },
}


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute Average Directional Index."""
    high = df["high"]
    low = df["low"]
    close = df["close"]

    plus_dm = high.diff().clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)

    # When plus_dm > minus_dm, keep plus_dm; else zero, and vice versa
    mask = plus_dm > minus_dm
    plus_dm = plus_dm.where(mask, 0)
    minus_dm = minus_dm.where(~mask, 0)

    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(period).mean()
    plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
    minus_di = 100 * (minus_dm.rolling(period).mean() / atr)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    adx = dx.rolling(period).mean()
    return adx


def compute_bb_width(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Compute Bollinger Band width as percentage of middle band."""
    sma = df["close"].rolling(period).mean()
    std = df["close"].rolling(period).std()
    upper = sma + 2 * std
    lower = sma - 2 * std
    width = (upper - lower) / sma * 100
    return width


def detect_regime(df: pd.DataFrame) -> dict:
    """
    Detect current market regime from OHLCV data.
    Returns regime type, confidence, and recommended strategy weights.
    """
    if df is None or df.empty or len(df) < 30:
        return {
            "regime": RANGING,
            "confidence": 0.0,
            "adx": 0,
            "bb_width": 0,
            "trend_direction": 0,
            "volatility_percentile": 50,
            "strategy_weights": REGIME_WEIGHTS[RANGING],
            "description": "Insufficient data",
        }

    close = df["close"].values
    adx = compute_adx(df)
    bb_width = compute_bb_width(df)

    current_adx = float(adx.iloc[-1]) if not pd.isna(adx.iloc[-1]) else 0
    current_bb = float(bb_width.iloc[-1]) if not pd.isna(bb_width.iloc[-1]) else 0

    # Trend direction: EMA 9 vs EMA 21
    ema_9 = pd.Series(close).ewm(span=9).mean().iloc[-1]
    ema_21 = pd.Series(close).ewm(span=21).mean().iloc[-1]
    ema_50 = pd.Series(close).ewm(span=min(50, len(close))).mean().iloc[-1]
    trend_direction = 1 if ema_9 > ema_21 else -1

    # Volatility percentile (current BB width vs historical)
    bb_vals = bb_width.dropna().values
    if len(bb_vals) > 10 and current_bb > 0:
        vol_pctile = float(np.sum(bb_vals < current_bb) / len(bb_vals) * 100)
    else:
        vol_pctile = 50

    # Returns for clustering
    returns = pd.Series(close).pct_change().dropna().values
    recent_returns = returns[-20:] if len(returns) >= 20 else returns
    abs_returns = np.abs(recent_returns)
    avg_abs_return = float(np.mean(abs_returns)) * 100 if len(abs_returns) > 0 else 0

    # Rule-based regime detection
    confidence = 0.0
    regime = RANGING

    if current_adx > 30:
        # Strong trend
        if trend_direction > 0:
            regime = TRENDING_UP
            confidence = min(current_adx / 50, 1.0)
        else:
            regime = TRENDING_DOWN
            confidence = min(current_adx / 50, 1.0)
    elif current_adx < 20 and (current_bb < np.median(bb_vals) if len(bb_vals) > 5 else True):
        # Weak trend + narrow bands → ranging
        regime = RANGING
        confidence = min((25 - current_adx) / 15, 1.0)
    elif (current_bb > np.percentile(bb_vals, 80) if len(bb_vals) > 5 else False):
        # Wide bands → volatile
        regime = VOLATILE
        confidence = min(current_bb / 10, 1.0)
    elif current_adx > 20 and avg_abs_return > 1.5:
        # Moderate trend with high returns → breakout
        regime = BREAKOUT
        confidence = 0.7

    confidence = round(max(0, min(confidence, 1.0)), 3)

    # Description
    descriptions = {
        TRENDING_UP: f"Uptrend detected (ADX={current_adx:.1f}). Momentum strategies favored.",
        TRENDING_DOWN: f"Downtrend detected (ADX={current_adx:.1f}). Short-side momentum favored.",
        RANGING: f"Range-bound market (ADX={current_adx:.1f}). Mean reversion strategies favored.",
        VOLATILE: f"High volatility (BB width={current_bb:.1f}%). Reduced position sizing recommended.",
        BREAKOUT: f"Potential breakout (ADX={current_adx:.1f}, returns={avg_abs_return:.2f}%). Watch for confirmation.",
    }

    return {
        "regime": regime,
        "confidence": confidence,
        "adx": round(current_adx, 2),
        "bb_width": round(current_bb, 2),
        "trend_direction": trend_direction,
        "ema_9": round(float(ema_9), 2),
        "ema_21": round(float(ema_21), 2),
        "ema_50": round(float(ema_50), 2),
        "volatility_percentile": round(vol_pctile, 1),
        "avg_abs_return_pct": round(avg_abs_return, 3),
        "strategy_weights": REGIME_WEIGHTS.get(regime, REGIME_WEIGHTS[RANGING]),
        "description": descriptions.get(regime, "Unknown regime"),
    }


def detect_regime_for_ticker(ticker: str, interval: str = "1d", days: int = 90) -> dict:
    """Convenience: fetch data and detect regime for a ticker."""
    from data.ingestion.fetcher import fetch_yfinance

    df = fetch_yfinance(ticker, interval=interval, days=days)
    if df is None or df.empty:
        return {"ticker": ticker, "error": "No data available", "regime": RANGING}

    result = detect_regime(df)
    result["ticker"] = ticker
    result["interval"] = interval
    return result
