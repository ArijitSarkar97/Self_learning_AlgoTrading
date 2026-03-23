"""
Multi-Timeframe Confluence — scores signals by agreement across timeframes.
If 15m=BUY and 1h=BUY and 1d=BUY → high confluence → higher confidence.
"""
from __future__ import annotations
from typing import Optional
from config.logging_config import get_logger
from data.features.indicators import compute_all_indicators

logger = get_logger(__name__)

TIMEFRAMES = ["15m", "1h", "1d"]
TF_WEIGHTS = {"15m": 0.3, "1h": 0.35, "1d": 0.35}


def _get_tf_signal(df) -> dict:
    """Extract signal from indicator-computed dataframe."""
    if df is None or df.empty or len(df) < 20:
        return {"signal": "NEUTRAL", "strength": 0}

    last = df.iloc[-1]

    signals = []
    # EMA trend
    if "ema_9" in last and "ema_21" in last:
        if last["ema_9"] > last["ema_21"]:
            signals.append(1)  # Bullish
        else:
            signals.append(-1)

    # RSI
    if "rsi" in last:
        rsi = last["rsi"]
        if rsi < 40:
            signals.append(1)  # Oversold → BUY
        elif rsi > 60:
            signals.append(-1)  # Overbought → SELL
        else:
            signals.append(0)

    # MACD
    if "macd" in last and "macd_signal" in last:
        if last["macd"] > last["macd_signal"]:
            signals.append(1)
        else:
            signals.append(-1)

    # Bollinger
    if "bb_upper" in last and "bb_lower" in last and "close" in last:
        close = last["close"]
        if close < last["bb_lower"]:
            signals.append(1)
        elif close > last["bb_upper"]:
            signals.append(-1)
        else:
            signals.append(0)

    # Momentum
    if "momentum" in last:
        if last["momentum"] > 0:
            signals.append(1)
        else:
            signals.append(-1)

    if not signals:
        return {"signal": "NEUTRAL", "strength": 0}

    avg = sum(signals) / len(signals)
    if avg > 0.3:
        return {"signal": "BUY", "strength": round(avg, 2)}
    elif avg < -0.3:
        return {"signal": "SELL", "strength": round(abs(avg), 2)}
    else:
        return {"signal": "NEUTRAL", "strength": round(abs(avg), 2)}


def compute_confluence(ticker: str) -> dict:
    """
    Compute multi-timeframe confluence for a ticker.
    Returns confluence score, per-TF signals, and recommendation.
    """
    from data.ingestion.fetcher import fetch_yfinance

    tf_results = {}

    for tf in TIMEFRAMES:
        try:
            days = {"15m": 10, "1h": 30, "1d": 180}.get(tf, 30)
            df = fetch_yfinance(ticker, interval=tf, days=days)
            if df is not None and not df.empty:
                df = compute_all_indicators(df)
                tf_results[tf] = _get_tf_signal(df)
            else:
                tf_results[tf] = {"signal": "NEUTRAL", "strength": 0}
        except Exception as e:
            logger.warning(f"Confluence {tf} failed for {ticker}: {e}")
            tf_results[tf] = {"signal": "NEUTRAL", "strength": 0}

    # Calculate confluence score
    score = 0
    direction_counts = {"BUY": 0, "SELL": 0, "NEUTRAL": 0}

    for tf, result in tf_results.items():
        weight = TF_WEIGHTS.get(tf, 0.33)
        sig = result["signal"]
        strength = result["strength"]
        direction_counts[sig] += 1

        if sig == "BUY":
            score += weight * strength
        elif sig == "SELL":
            score -= weight * strength

    # Determine confluence level
    all_agree = len(set(r["signal"] for r in tf_results.values() if r["signal"] != "NEUTRAL")) <= 1
    buy_count = direction_counts["BUY"]
    sell_count = direction_counts["SELL"]

    if buy_count == 3:
        level = "STRONG_BUY"
        confluence_pct = 100
    elif sell_count == 3:
        level = "STRONG_SELL"
        confluence_pct = 100
    elif buy_count == 2:
        level = "BUY"
        confluence_pct = 67
    elif sell_count == 2:
        level = "SELL"
        confluence_pct = 67
    elif buy_count == 1 and sell_count == 1:
        level = "MIXED"
        confluence_pct = 33
    else:
        level = "NEUTRAL"
        confluence_pct = 0

    return {
        "ticker": ticker,
        "timeframes": tf_results,
        "confluence_score": round(score, 3),
        "confluence_level": level,
        "confluence_pct": confluence_pct,
        "direction_counts": direction_counts,
    }
