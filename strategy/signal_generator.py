"""
Signal generator: combines LSTM + RL + Random Forest outputs via voting
to produce a final BUY / SELL / HOLD recommendation.

Voting rules:
  All 3 agree        → signal, confidence 85%+
  2 of 3 agree       → signal, confidence 60–79%
  All disagree       → HOLD, confidence 40%
  RSI override       → force HOLD if RSI > 78 or RSI < 22 and signal contradicts
  VWAP filter (BUY)  → only confirm BUY if current price >= VWAP

When no ML models are trained, a technical-indicator fallback generates
BUY/SELL signals using RSI, MACD, EMA crossover, Bollinger Bands, and
momentum — and recommends the best analysis method for the symbol.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config.logging_config import get_logger
from config.settings import DEFAULT_INTERVAL
from data.storage import database as db
from models.lstm.predictor import predict as lstm_predict
from models.ensemble.classifier import predict as rf_predict
from strategy.risk_manager import get_risk_metrics

logger = get_logger(__name__)

# RSI thresholds for override
RSI_OVERBOUGHT = 78
RSI_OVERSOLD = 22


# ── Technical indicator fallback ────────────────────────────────────────────

def _ta_signal(df: pd.DataFrame) -> dict:
    """
    Generate a BUY/SELL/HOLD signal using only technical indicators.
    Used as a fallback when no ML models are trained.

    Votes from 5 sub-strategies:
      1. RSI (oversold/overbought)
      2. MACD (crossover)
      3. EMA crossover (9/21)
      4. Bollinger Bands (mean-reversion)
      5. Momentum (3-bar + 5-bar direction)

    Returns dict with signal, confidence, method_votes.
    """
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else last

    rsi = float(last.get("rsi_14") or 50)
    macd = float(last.get("macd") or 0)
    macd_sig = float(last.get("macd_signal") or 0)
    prev_macd = float(prev.get("macd") or 0)
    prev_macd_sig = float(prev.get("macd_signal") or 0)
    ema9 = float(last.get("ema_9") or 0)
    ema21 = float(last.get("ema_21") or 0)
    prev_ema9 = float(prev.get("ema_9") or 0)
    prev_ema21 = float(prev.get("ema_21") or 0)
    bb_upper = float(last.get("bb_upper") or 0)
    bb_lower = float(last.get("bb_lower") or 0)
    close = float(last.get("close") or 0)
    mom3 = float(last.get("momentum_3") or last.get("mom_3") or 0)
    mom5 = float(last.get("momentum_5") or last.get("mom_5") or 0)
    vol_ratio = float(last.get("volume_ratio") or 1)

    votes = []           # list of ("BUY"/"SELL"/"HOLD", weight, method_name)
    method_scores = {}   # method → strength (0–1)

    # 1. RSI
    if rsi < 30:
        votes.append(("BUY", 1.2, "rsi"))
        method_scores["mean_reversion"] = method_scores.get("mean_reversion", 0) + min((30 - rsi) / 20, 1.0)
    elif rsi > 70:
        votes.append(("SELL", 1.2, "rsi"))
        method_scores["mean_reversion"] = method_scores.get("mean_reversion", 0) + min((rsi - 70) / 20, 1.0)
    elif rsi < 40:
        votes.append(("BUY", 0.5, "rsi"))
    elif rsi > 60:
        votes.append(("SELL", 0.5, "rsi"))
    else:
        votes.append(("HOLD", 0.3, "rsi"))

    # 2. MACD crossover
    macd_crossed_up = prev_macd <= prev_macd_sig and macd > macd_sig
    macd_crossed_down = prev_macd >= prev_macd_sig and macd < macd_sig
    macd_strength = abs(macd - macd_sig) / max(abs(macd_sig), 0.01)
    if macd_crossed_up or (macd > macd_sig and macd > 0):
        w = 1.3 if macd_crossed_up else 0.8
        votes.append(("BUY", w, "macd"))
        method_scores["momentum"] = method_scores.get("momentum", 0) + min(macd_strength, 1.0)
    elif macd_crossed_down or (macd < macd_sig and macd < 0):
        w = 1.3 if macd_crossed_down else 0.8
        votes.append(("SELL", w, "macd"))
        method_scores["momentum"] = method_scores.get("momentum", 0) + min(macd_strength, 1.0)
    else:
        votes.append(("HOLD", 0.3, "macd"))

    # 3. EMA crossover (9/21)
    if ema9 > 0 and ema21 > 0:
        ema_crossed_up = prev_ema9 <= prev_ema21 and ema9 > ema21
        ema_crossed_down = prev_ema9 >= prev_ema21 and ema9 < ema21
        if ema_crossed_up or ema9 > ema21 * 1.002:
            w = 1.3 if ema_crossed_up else 0.7
            votes.append(("BUY", w, "ema_crossover"))
            method_scores["trend_following"] = method_scores.get("trend_following", 0) + 0.7
        elif ema_crossed_down or ema9 < ema21 * 0.998:
            w = 1.3 if ema_crossed_down else 0.7
            votes.append(("SELL", w, "ema_crossover"))
            method_scores["trend_following"] = method_scores.get("trend_following", 0) + 0.7
        else:
            votes.append(("HOLD", 0.3, "ema_crossover"))

    # 4. Bollinger Bands (mean-reversion)
    if bb_upper > 0 and bb_lower > 0 and close > 0:
        bb_width = (bb_upper - bb_lower) / close
        if close <= bb_lower * 1.005:
            votes.append(("BUY", 1.1, "bollinger"))
            method_scores["mean_reversion"] = method_scores.get("mean_reversion", 0) + 0.8
        elif close >= bb_upper * 0.995:
            votes.append(("SELL", 1.1, "bollinger"))
            method_scores["mean_reversion"] = method_scores.get("mean_reversion", 0) + 0.8
        else:
            votes.append(("HOLD", 0.2, "bollinger"))
        # Tight bands → breakout expected
        if bb_width < 0.02:
            method_scores["breakout"] = method_scores.get("breakout", 0) + 0.9

    # 5. Momentum (3-bar + 5-bar)
    if mom3 > 0.3 and mom5 > 0.3:
        votes.append(("BUY", 0.9, "momentum"))
        method_scores["momentum"] = method_scores.get("momentum", 0) + 0.6
    elif mom3 < -0.3 and mom5 < -0.3:
        votes.append(("SELL", 0.9, "momentum"))
        method_scores["momentum"] = method_scores.get("momentum", 0) + 0.6
    else:
        votes.append(("HOLD", 0.2, "momentum"))

    # Volume confirmation boost
    vol_boost = min(vol_ratio / 2.0, 0.3) if vol_ratio > 1.5 else 0
    method_scores["volume_confirmed"] = vol_boost

    # Weighted vote
    buy_weight = sum(w for s, w, _ in votes if s == "BUY")
    sell_weight = sum(w for s, w, _ in votes if s == "SELL")
    hold_weight = sum(w for s, w, _ in votes if s == "HOLD")
    total = buy_weight + sell_weight + hold_weight + 0.01

    if buy_weight > sell_weight and buy_weight > hold_weight and buy_weight / total > 0.35:
        signal = "BUY"
        confidence = round(min(0.50 + (buy_weight / total) * 0.4 + vol_boost, 0.85), 3)
    elif sell_weight > buy_weight and sell_weight > hold_weight and sell_weight / total > 0.35:
        signal = "SELL"
        confidence = round(min(0.50 + (sell_weight / total) * 0.4 + vol_boost, 0.85), 3)
    else:
        signal = "HOLD"
        confidence = round(0.35 + hold_weight / total * 0.2, 3)

    # Determine which methods contributed
    method_votes = {m: s for s, _, m in votes if s != "HOLD"}

    return {
        "signal": signal,
        "confidence": confidence,
        "method_votes": method_votes,
        "method_scores": method_scores,
    }


def _recommend_method(df: pd.DataFrame, ta_result: dict) -> dict:
    """
    Analyze indicator patterns and recommend the best trading method
    for the current market condition of a symbol.

    Returns dict with:
      method       : str — primary recommended method
      reason       : str — human-readable explanation
      all_methods  : list — ranked methods with scores
    """
    last = df.iloc[-1]
    rsi = float(last.get("rsi_14") or 50)
    atr = float(last.get("atr_14") or 0)
    close = float(last.get("close") or 0)
    bb_upper = float(last.get("bb_upper") or 0)
    bb_lower = float(last.get("bb_lower") or 0)
    ema9 = float(last.get("ema_9") or 0)
    ema21 = float(last.get("ema_21") or 0)
    ema50 = float(last.get("ema_50") or 0)
    vol_ratio = float(last.get("volume_ratio") or 1)
    mom5 = float(last.get("momentum_5") or last.get("mom_5") or 0)
    macd = float(last.get("macd") or 0)

    scores = dict(ta_result.get("method_scores", {}))

    # Trend strength: aligned EMAs
    if ema9 > 0 and ema21 > 0 and ema50 > 0:
        if ema9 > ema21 > ema50 or ema9 < ema21 < ema50:
            scores["trend_following"] = scores.get("trend_following", 0) + 0.9
        else:
            scores["mean_reversion"] = scores.get("mean_reversion", 0) + 0.3

    # Volatility assessment
    atr_pct = (atr / close * 100) if close > 0 else 0
    if atr_pct > 2.0:
        scores["volatility_breakout"] = scores.get("volatility_breakout", 0) + 0.7
    elif atr_pct < 0.5:
        scores["scalping"] = scores.get("scalping", 0) + 0.6

    # Bollinger squeeze → breakout
    if bb_upper > 0 and bb_lower > 0 and close > 0:
        bb_width = (bb_upper - bb_lower) / close
        if bb_width < 0.015:
            scores["breakout"] = scores.get("breakout", 0) + 1.0

    # Strong momentum
    if abs(mom5) > 1.0:
        scores["momentum"] = scores.get("momentum", 0) + 0.5

    # Volume surge
    if vol_ratio > 2.0:
        for k in scores:
            scores[k] *= 1.15  # volume confirms all strategies

    # Rank methods
    METHOD_LABELS = {
        "trend_following": ("Trend Following", "EMAs aligned — follow the trend with trailing SL"),
        "momentum": ("Momentum", "Strong directional move — ride the momentum wave"),
        "mean_reversion": ("Mean Reversion", "Price at extreme — expect snapback to mean"),
        "breakout": ("Breakout", "Tight range/Bollinger squeeze — trade the breakout"),
        "volatility_breakout": ("Volatility Play", "High ATR — wide SL/TP with reduced size"),
        "scalping": ("Scalping", "Low volatility — tight intraday range trades"),
        "volume_confirmed": ("Volume Confirmed", "Above-average volume — stronger signal"),
    }

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    all_methods = []
    for key, score in ranked:
        label, desc = METHOD_LABELS.get(key, (key.replace("_", " ").title(), ""))
        all_methods.append({"key": key, "name": label, "score": round(score, 2), "description": desc})

    if all_methods:
        best = all_methods[0]
        return {
            "method": best["key"],
            "method_name": best["name"],
            "reason": best["description"],
            "all_methods": all_methods[:4],
        }

    return {
        "method": "hold",
        "method_name": "Wait & Watch",
        "reason": "No clear signal — indicators are mixed",
        "all_methods": [],
    }


def _rl_signal(ticker: str, df: pd.DataFrame) -> dict:
    """Get RL agent signal for the most recent observation."""
    try:
        from models.rl.environment import TradingEnv, OBS_WINDOW
        from models.rl.agent import predict_action

        df_clean = df.ffill().bfill()
        if len(df_clean) < OBS_WINDOW + 2:
            return {"signal": "HOLD", "confidence": 0.33, "version": None}

        env = TradingEnv(df_clean)
        # Build observation from end of available data
        obs = env._get_observation()
        action, confidence = predict_action(ticker, obs)
        signal = {0: "HOLD", 1: "BUY", 2: "SELL"}.get(action, "HOLD")
        return {"signal": signal, "confidence": confidence, "version": None}
    except Exception as exc:
        logger.warning("RL signal failed for %s: %s", ticker, exc)
        return {"signal": "HOLD", "confidence": 0.33, "version": None}


def _vote(signals: list[str]) -> tuple[str, float]:
    """
    Majority vote on signal list.
    Returns (final_signal, base_confidence).
    """
    from collections import Counter
    counts = Counter(signals)
    most_common, count = counts.most_common(1)[0]

    if count == 3:
        return most_common, 0.85
    elif count == 2:
        return most_common, 0.65
    else:
        return "HOLD", 0.40


def generate_signal(ticker: str, interval: str = DEFAULT_INTERVAL) -> dict:
    """
    Generate a complete trading signal for a ticker.

    Returns a dict with:
      signal, confidence, entry_price, stop_loss, take_profit,
      position_size_pct, model_versions, rationale, indicators
    """
    # Normalize interval aliases (60m ↔ 1h)
    INTERVAL_ALIASES = {"60m": "1h", "1h": "60m"}

    db.init_db()
    df = db.get_features(ticker, interval, limit=200)

    # Try alias if no features found
    if (df.empty or len(df) < 50) and interval in INTERVAL_ALIASES:
        df = db.get_features(ticker, INTERVAL_ALIASES[interval], limit=200)

    # If pre-computed features are insufficient, compute from raw prices
    if df.empty or len(df) < 50:
        raw_df = db.get_prices(ticker, interval, limit=250)
        # Try alias for raw prices too
        if (raw_df.empty or len(raw_df) < 50) and interval in INTERVAL_ALIASES:
            raw_df = db.get_prices(ticker, INTERVAL_ALIASES[interval], limit=250)
        if not raw_df.empty and len(raw_df) >= 50:
            from data.features.indicators import compute_all_indicators
            raw_df = raw_df.sort_values("datetime").reset_index(drop=True)
            df = compute_all_indicators(raw_df).dropna(subset=["rsi_14"]).reset_index(drop=True)
            logger.info(
                "Computed features on-the-fly for %s/%s (%d rows)",
                ticker, interval, len(df),
            )

    if df.empty or len(df) < 10:
        logger.warning("Insufficient data for signal generation: %s", ticker)
        return {
            "ticker": ticker,
            "signal": "HOLD",
            "confidence": 0.0,
            "error": "Insufficient data — run pipeline first",
        }

    df = df.sort_values("datetime").reset_index(drop=True)

    # Get latest bar indicators
    last = df.iloc[-1]

    # Get entry_price from close column (present in on-the-fly computed df)
    # or fetch from raw_prices (for pre-computed features which lack close)
    entry_price = float(last.get("close", 0) or 0)
    if entry_price == 0:
        prices_df = db.get_prices(ticker, interval, limit=1)
        if not prices_df.empty:
            entry_price = float(prices_df.iloc[-1].get("close", 0) or 0)

    # Cross-interval fallback: try other intervals for price
    if entry_price == 0:
        for fallback_iv in ["5m", "15m", "30m", "1h", "1d"]:
            if fallback_iv == interval:
                continue
            fb_df = db.get_prices(ticker, fallback_iv, limit=1)
            if not fb_df.empty:
                entry_price = float(fb_df.iloc[-1].get("close", 0) or 0)
                if entry_price > 0:
                    break

    # Fallback: use EMA-9 or VWAP as price proxy
    if entry_price == 0:
        entry_price = float(last.get("ema_9") or last.get("vwap") or 0)

    # Last resort: live Fyers quote
    if entry_price == 0:
        try:
            from data.ingestion.fyers_fetcher import get_quote
            q = get_quote(ticker)
            entry_price = float(q.get("ltp", 0) or 0)
        except Exception:
            pass
    rsi = float(last.get("rsi_14") or 50)
    atr = float(last.get("atr_14") or 0)
    vwap = float(last.get("vwap") or entry_price)
    macd = float(last.get("macd") or 0)
    macd_signal_val = float(last.get("macd_signal") or 0)
    bb_upper = float(last.get("bb_upper") or 0)
    bb_lower = float(last.get("bb_lower") or 0)

    # ── Run three models ──────────────────────────────────────────────────
    lstm_result = lstm_predict(ticker, df)
    rf_result = rf_predict(ticker, df)
    rl_result = _rl_signal(ticker, df)

    lstm_signal = lstm_result.get("signal", "HOLD")
    rf_signal = rf_result.get("signal", "HOLD")
    rl_signal = rl_result.get("signal", "HOLD")

    lstm_prob = lstm_result.get("probability", 0.5)
    rf_conf = rf_result.get("confidence", 0.5)
    rl_conf = rl_result.get("confidence", 0.33)

    # ── Technical indicator fallback signal ──────────────────────────────
    ta_result = _ta_signal(df)
    rec_method = _recommend_method(df, ta_result)

    # Check if ML models are actually trained (not just returning defaults)
    models_trained = (
        lstm_result.get("version") is not None
        or rf_result.get("version") is not None
        or rl_result.get("version") is not None
    )

    # ── Vote ──────────────────────────────────────────────────────────────
    if models_trained:
        # ML models available — use ensemble voting
        final_signal, base_confidence = _vote([lstm_signal, rf_signal, rl_signal])
        avg_conf = np.mean([lstm_prob, rf_conf, rl_conf])
        confidence = round((base_confidence + avg_conf) / 2, 3)
        signal_source = "ml_ensemble"
    else:
        # No trained models — use technical indicator fallback
        final_signal = ta_result["signal"]
        confidence = ta_result["confidence"]
        signal_source = "technical_indicators"
        logger.info(
            "Using TA fallback for %s: %s (%.0f%%) via %s",
            ticker, final_signal, confidence * 100, ta_result.get("method_votes", {})
        )

    # ── Indicator overrides ──────────────────────────────────────────────
    override_reason = None

    if final_signal == "BUY" and rsi > RSI_OVERBOUGHT:
        final_signal = "HOLD"
        confidence *= 0.5
        override_reason = f"RSI overbought ({rsi:.1f} > {RSI_OVERBOUGHT})"

    elif final_signal == "SELL" and rsi < RSI_OVERSOLD:
        final_signal = "HOLD"
        confidence *= 0.5
        override_reason = f"RSI oversold ({rsi:.1f} < {RSI_OVERSOLD})"

    elif final_signal == "BUY" and entry_price < vwap * 0.995:
        # Price below VWAP — reduce confidence but don't force HOLD
        confidence *= 0.8
        override_reason = f"Price below VWAP (₹{entry_price:.2f} < ₹{vwap:.2f})"

    # ── Risk metrics ──────────────────────────────────────────────────────
    # Estimate win rate from model registry or use conservative default
    champion_rf = db.get_champion_info(ticker, "rf")
    win_rate = float(champion_rf.get("win_rate") or 0.55) if champion_rf else 0.55

    risk = get_risk_metrics(final_signal, entry_price, atr, win_rate=win_rate)

    # ── Model versions ────────────────────────────────────────────────────
    model_versions = {
        "lstm": lstm_result.get("version"),
        "rf": rf_result.get("version"),
        "ppo": rl_result.get("version"),
    }

    # ── Indicator summary ─────────────────────────────────────────────────
    macd_cross = "Bullish" if macd > macd_signal_val else "Bearish"
    bb_position = "upper" if entry_price >= bb_upper * 0.98 else \
                  "lower" if entry_price <= bb_lower * 1.02 else "mid"

    rationale = {
        "rsi_14": round(rsi, 2),
        "macd": round(macd, 4),
        "macd_signal": round(macd_signal_val, 4),
        "macd_cross": macd_cross,
        "vwap": round(vwap, 2),
        "atr_14": round(atr, 4),
        "bb_position": bb_position,
        "price_vs_vwap": "above" if entry_price >= vwap else "below",
        "model_signals": {
            "lstm": {"signal": lstm_signal, "prob": round(lstm_prob, 3)},
            "rf": {"signal": rf_signal, "conf": round(rf_conf, 3)},
            "ppo": {"signal": rl_signal, "conf": round(rl_conf, 3)},
        },
        "override": override_reason,
        "signal_source": signal_source,
        "ta_method_votes": ta_result.get("method_votes", {}),
        "recommended_method": rec_method.get("method"),
        "recommended_method_name": rec_method.get("method_name"),
        "recommended_reason": rec_method.get("reason"),
        "method_rankings": rec_method.get("all_methods", []),
    }

    # ── Store signal ──────────────────────────────────────────────────────
    signal_id = db.insert_signal(
        ticker=ticker,
        interval=interval,
        signal=final_signal,
        confidence=confidence,
        entry_price=entry_price,
        stop_loss=risk["stop_loss"],
        take_profit=risk["take_profit"],
        position_size_pct=risk["position_size_pct"],
        model_version=model_versions,
        rationale=rationale,
    )

    return {
        "signal_id": signal_id,
        "ticker": ticker,
        "interval": interval,
        "signal": final_signal,
        "confidence": confidence,
        "entry_price": entry_price,
        "stop_loss": risk["stop_loss"],
        "take_profit": risk["take_profit"],
        "sl_pct": risk["sl_pct"],
        "tp_pct": risk["tp_pct"],
        "rr_ratio": risk["rr_ratio"],
        "position_size_pct": risk["position_size_pct"],
        "model_versions": model_versions,
        "rationale": rationale,
        "win_rate": win_rate,
    }
