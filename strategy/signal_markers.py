"""
Compute historical BUY/SELL signal markers across all bars in a DataFrame.

Uses the same TA voting logic as signal_generator._ta_signal but applied
to every row (with lookback), returning a list of marker dicts for chart overlay.
"""

from __future__ import annotations
import pandas as pd
from config.logging_config import get_logger

logger = get_logger(__name__)


def compute_signal_markers(df: pd.DataFrame, prices_df: pd.DataFrame = None) -> list[dict]:
    """
    Walk through each bar in df and compute a BUY/SELL signal using TA voting.
    Returns only BUY and SELL markers (HOLD bars are skipped).

    Args:
        df: Features dataframe (from get_features)
        prices_df: Optional OHLCV dataframe (from get_prices) for close prices

    Each marker: {"time": unix_ts, "signal": "BUY"|"SELL", "price": float, "confidence": float}
    """
    if df.empty or len(df) < 5:
        return []

    df = df.sort_values("datetime").reset_index(drop=True)

    # Merge close prices from prices_df if available
    if prices_df is not None and not prices_df.empty and "close" not in df.columns:
        prices_df = prices_df.sort_values("datetime").reset_index(drop=True)
        # Create a lookup by datetime
        price_lookup = {}
        for _, row in prices_df.iterrows():
            dt = str(row["datetime"])
            price_lookup[dt] = float(row["close"])
        df["close"] = df["datetime"].apply(lambda x: price_lookup.get(str(x), 0))

    markers = []
    prev_signal = "HOLD"
    cooldown = 0  # prevent signal spam — min 3 bars between signals

    for i in range(2, len(df)):
        if cooldown > 0:
            cooldown -= 1
            continue

        curr = df.iloc[i]
        prev = df.iloc[i - 1]

        rsi = float(curr.get("rsi_14") or 50)
        macd = float(curr.get("macd") or 0)
        macd_sig = float(curr.get("macd_signal") or 0)
        prev_macd = float(prev.get("macd") or 0)
        prev_macd_sig = float(prev.get("macd_signal") or 0)
        ema9 = float(curr.get("ema_9") or 0)
        ema21 = float(curr.get("ema_21") or 0)
        prev_ema9 = float(prev.get("ema_9") or 0)
        prev_ema21 = float(prev.get("ema_21") or 0)
        bb_upper = float(curr.get("bb_upper") or 0)
        bb_lower = float(curr.get("bb_lower") or 0)
        close = float(curr.get("close") or 0) if "close" in df.columns else float((bb_upper + bb_lower) / 2 if bb_upper and bb_lower else 0)
        # Column names may differ: momentum_3 vs mom_3
        mom3 = float(curr.get("momentum_3") or curr.get("mom_3") or 0)
        mom5 = float(curr.get("momentum_5") or curr.get("mom_5") or 0)
        vol_ratio = float(curr.get("volume_ratio") or 1)

        if close == 0:
            continue

        votes = []  # (signal, weight)

        # 1. RSI
        if rsi < 30:
            votes.append(("BUY", 1.2))
        elif rsi > 70:
            votes.append(("SELL", 1.2))
        elif rsi < 40:
            votes.append(("BUY", 0.5))
        elif rsi > 60:
            votes.append(("SELL", 0.5))
        else:
            votes.append(("HOLD", 0.3))

        # 2. MACD crossover
        macd_crossed_up = prev_macd <= prev_macd_sig and macd > macd_sig
        macd_crossed_down = prev_macd >= prev_macd_sig and macd < macd_sig
        if macd_crossed_up or (macd > macd_sig and macd > 0):
            w = 1.3 if macd_crossed_up else 0.8
            votes.append(("BUY", w))
        elif macd_crossed_down or (macd < macd_sig and macd < 0):
            w = 1.3 if macd_crossed_down else 0.8
            votes.append(("SELL", w))
        else:
            votes.append(("HOLD", 0.3))

        # 3. EMA crossover (9/21)
        if ema9 > 0 and ema21 > 0:
            ema_crossed_up = prev_ema9 <= prev_ema21 and ema9 > ema21
            ema_crossed_down = prev_ema9 >= prev_ema21 and ema9 < ema21
            if ema_crossed_up or ema9 > ema21 * 1.002:
                w = 1.3 if ema_crossed_up else 0.7
                votes.append(("BUY", w))
            elif ema_crossed_down or ema9 < ema21 * 0.998:
                w = 1.3 if ema_crossed_down else 0.7
                votes.append(("SELL", w))
            else:
                votes.append(("HOLD", 0.3))

        # 4. Bollinger Bands
        if bb_upper > 0 and bb_lower > 0:
            if close <= bb_lower * 1.005:
                votes.append(("BUY", 1.1))
            elif close >= bb_upper * 0.995:
                votes.append(("SELL", 1.1))
            else:
                votes.append(("HOLD", 0.2))

        # 5. Momentum
        if mom3 > 0.3 and mom5 > 0.3:
            votes.append(("BUY", 0.9))
        elif mom3 < -0.3 and mom5 < -0.3:
            votes.append(("SELL", 0.9))
        else:
            votes.append(("HOLD", 0.2))

        # Weighted vote
        buy_w = sum(w for s, w in votes if s == "BUY")
        sell_w = sum(w for s, w in votes if s == "SELL")
        hold_w = sum(w for s, w in votes if s == "HOLD")
        total = buy_w + sell_w + hold_w + 0.01

        vol_boost = min(vol_ratio / 2.0, 0.3) if vol_ratio > 1.5 else 0

        if buy_w > sell_w and buy_w > hold_w and buy_w / total > 0.35:
            signal = "BUY"
            confidence = round(min(0.50 + (buy_w / total) * 0.4 + vol_boost, 0.85), 3)
        elif sell_w > buy_w and sell_w > hold_w and sell_w / total > 0.35:
            signal = "SELL"
            confidence = round(min(0.50 + (sell_w / total) * 0.4 + vol_boost, 0.85), 3)
        else:
            signal = "HOLD"
            confidence = 0

        # Only emit on signal change (avoid repeated same-direction markers)
        if signal != "HOLD" and signal != prev_signal:
            dt = curr.get("datetime")
            if hasattr(dt, "timestamp"):
                ts = int(dt.timestamp())
            else:
                import pandas as _pd
                ts = int(_pd.Timestamp(dt).timestamp())

            markers.append({
                "time": ts,
                "signal": signal,
                "price": close,
                "confidence": confidence,
            })
            prev_signal = signal
            cooldown = 3  # skip next 3 bars to avoid clusters

    return markers
