"""
Smart Money Concept (SMC) Combined Strategy

Combines all SMC components into trading signals:
1. Market Structure (BOS/CHOCH) for trend & reversals
2. Liquidity zones for institutional levels
3. Volume analysis for confirmation
4. Session filtering for active hours only

Multiple strategy variants with different aggressiveness levels.
"""

from __future__ import annotations
import pandas as pd
import numpy as np

from strategy.smc.structure_engine import get_structure_signals
from strategy.smc.liquidity_detector import detect_liquidity_zones
from strategy.smc.volume_analyzer import analyze_volume
from strategy.smc.session_filter import apply_session_filter


def compute_smc_features(df: pd.DataFrame, swing_lookback: int = 5,
                         liq_lookback: int = 20, vol_lookback: int = 20,
                         ticker: str = "") -> pd.DataFrame:
    """
    Compute all SMC features in one pass.
    Returns combined DataFrame with all structure, liquidity, and volume columns.
    """
    struct = get_structure_signals(df, lookback=swing_lookback)
    liq = detect_liquidity_zones(df, lookback=liq_lookback)
    vol = analyze_volume(df, lookback=vol_lookback)
    session = apply_session_filter(df, ticker=ticker)

    combined = pd.concat([struct, liq, vol], axis=1)
    combined["active_session"] = session
    return combined


# ═══════════════════════════════════════════════════════════════════════
# STRATEGY 1: SMC BOS + Volume
# Trend continuation: BOS confirmed by volume spike
# ═══════════════════════════════════════════════════════════════════════

def signals_smc_bos_volume(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    BOS (Break of Structure) with volume confirmation.
    - Bullish BOS + volume spike → BUY
    - Bearish BOS + volume spike → SELL
    - Filters out weak breakouts (no volume = fake move)
    """
    swing_lb = params.get("swing_lookback", 5)
    vol_lb = params.get("vol_lookback", 20)
    vol_mult = params.get("vol_mult", 1.5)

    feat = compute_smc_features(df, swing_lookback=swing_lb, vol_lookback=vol_lb)

    bos = feat["bos"]
    vol_spike = feat["vol_spike"]
    weak = feat["weak_breakout"]
    session = feat["active_session"]

    signals = pd.Series("HOLD", index=df.index)
    # BUY: Bullish BOS + volume confirms + not a weak breakout
    signals[(bos == 1) & vol_spike & (~weak) & session] = "BUY"
    # SELL: Bearish BOS + volume confirms
    signals[(bos == -1) & vol_spike & (~weak) & session] = "SELL"
    return signals


# ═══════════════════════════════════════════════════════════════════════
# STRATEGY 2: SMC CHOCH Reversal
# Trend reversal: CHOCH detected, confirmed by volume
# ═══════════════════════════════════════════════════════════════════════

def signals_smc_choch_reversal(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    CHOCH (Change of Character) reversal strategy.
    - Bullish CHOCH (downtrend breaking) + volume → BUY
    - Bearish CHOCH (uptrend breaking) + volume → SELL
    """
    swing_lb = params.get("swing_lookback", 5)
    vol_lb = params.get("vol_lookback", 20)

    feat = compute_smc_features(df, swing_lookback=swing_lb, vol_lookback=vol_lb)

    choch = feat["choch"]
    vol_spike = feat["vol_spike"]
    session = feat["active_session"]

    signals = pd.Series("HOLD", index=df.index)
    # BUY: Bullish CHOCH (reversal from downtrend)
    signals[(choch == 1) & vol_spike & session] = "BUY"
    # SELL: Bearish CHOCH (reversal from uptrend)
    signals[(choch == -1) & vol_spike & session] = "SELL"
    return signals


# ═══════════════════════════════════════════════════════════════════════
# STRATEGY 3: SMC Liquidity Sweep
# Fake breakout detection: price sweeps liquidity then reverses
# ═══════════════════════════════════════════════════════════════════════

def signals_smc_liquidity_sweep(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    Liquidity sweep reversal strategy.
    - Price sweeps above resistance (grabs stops) then reverses → SELL
    - Price sweeps below support (grabs stops) then reverses → BUY
    - Volume confirms institutional activity
    """
    liq_lb = params.get("liq_lookback", 20)
    vol_lb = params.get("vol_lookback", 20)

    feat = compute_smc_features(df, liq_lookback=liq_lb, vol_lookback=vol_lb)

    sweep_high = feat["liq_sweep_high"]  # Swept above then reversed
    sweep_low = feat["liq_sweep_low"]    # Swept below then reversed
    vol_spike = feat["vol_spike"]
    session = feat["active_session"]

    signals = pd.Series("HOLD", index=df.index)
    # BUY: Liquidity sweep below support (stop hunt) + volume
    signals[sweep_low & vol_spike & session] = "BUY"
    # SELL: Liquidity sweep above resistance (stop hunt) + volume
    signals[sweep_high & vol_spike & session] = "SELL"
    return signals


# ═══════════════════════════════════════════════════════════════════════
# STRATEGY 4: SMC Full (BOS + CHOCH + Liquidity + Volume)
# The complete SMC entry model
# ═══════════════════════════════════════════════════════════════════════

def signals_smc_full(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    Full SMC strategy combining all components:

    BUY SETUP:
    1. Market was in downtrend
    2. Bullish CHOCH occurs (trend shift signal)
    3. Price pulls back to liquidity zone (near support)
    4. Bullish BOS confirms new uptrend OR strong volume at support
    5. Volume spike confirms institutional buying

    SELL SETUP:
    1. Market was in uptrend
    2. Bearish CHOCH occurs
    3. Price near resistance / liquidity zone
    4. Bearish BOS confirms OR strong volume at resistance
    5. Volume spike confirms institutional selling
    """
    swing_lb = params.get("swing_lookback", 5)
    liq_lb = params.get("liq_lookback", 20)
    vol_lb = params.get("vol_lookback", 20)

    feat = compute_smc_features(df, swing_lookback=swing_lb,
                                liq_lookback=liq_lb, vol_lookback=vol_lb)

    bos = feat["bos"]
    choch = feat["choch"]
    trend = feat["trend"]
    near_liq_low = feat["near_liq_low"]
    near_liq_high = feat["near_liq_high"]
    sweep_low = feat["liq_sweep_low"]
    sweep_high = feat["liq_sweep_high"]
    vol_spike = feat["vol_spike"]
    strong_bull = feat["strong_bull_vol"]
    strong_bear = feat["strong_bear_vol"]
    weak = feat["weak_breakout"]
    session = feat["active_session"]

    signals = pd.Series("HOLD", index=df.index)

    # ── BUY CONDITIONS ──
    # Option A: CHOCH reversal at liquidity zone
    buy_choch = (choch == 1) & (near_liq_low | sweep_low) & vol_spike & session
    # Option B: BOS continuation with volume (trend already up)
    buy_bos = (bos == 1) & vol_spike & (~weak) & session
    # Option C: Strong bullish volume at support zone
    buy_support = strong_bull & near_liq_low & session

    signals[buy_choch | buy_bos | buy_support] = "BUY"

    # ── SELL CONDITIONS ──
    # Option A: CHOCH reversal at resistance
    sell_choch = (choch == -1) & (near_liq_high | sweep_high) & vol_spike & session
    # Option B: BOS continuation downward with volume
    sell_bos = (bos == -1) & vol_spike & (~weak) & session
    # Option C: Strong bearish volume at resistance
    sell_resistance = strong_bear & near_liq_high & session

    signals[sell_choch | sell_bos | sell_resistance] = "SELL"

    return signals


# ═══════════════════════════════════════════════════════════════════════
# STRATEGY 5: SMC Structure + Volume Delta
# Uses volume delta (buying vs selling pressure) with structure
# ═══════════════════════════════════════════════════════════════════════

def signals_smc_volume_delta(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    Structure + Volume Delta strategy.
    Uses volume delta (net buying/selling pressure) to confirm structure breaks.
    - Bullish BOS/CHOCH + positive volume delta → BUY
    - Bearish BOS/CHOCH + negative volume delta → SELL
    """
    swing_lb = params.get("swing_lookback", 5)
    vol_lb = params.get("vol_lookback", 20)

    feat = compute_smc_features(df, swing_lookback=swing_lb, vol_lookback=vol_lb)

    bos = feat["bos"]
    choch = feat["choch"]
    vol_delta_ma = feat["vol_delta_ma"]
    session = feat["active_session"]

    bullish_structure = (bos == 1) | (choch == 1)
    bearish_structure = (bos == -1) | (choch == -1)
    positive_delta = vol_delta_ma > 0  # Net buying pressure
    negative_delta = vol_delta_ma < 0  # Net selling pressure

    signals = pd.Series("HOLD", index=df.index)
    signals[bullish_structure & positive_delta & session] = "BUY"
    signals[bearish_structure & negative_delta & session] = "SELL"
    return signals


# ═══════════════════════════════════════════════════════════════════════
# STRATEGY 6: SMC Trend + Liquidity
# Follow the trend, enter at liquidity zones
# ═══════════════════════════════════════════════════════════════════════

def signals_smc_trend_liquidity(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    Trend following at liquidity zones.
    - Uptrend + price at support/liquidity zone + volume → BUY
    - Downtrend + price at resistance/liquidity zone + volume → SELL
    """
    swing_lb = params.get("swing_lookback", 5)
    liq_lb = params.get("liq_lookback", 20)
    vol_lb = params.get("vol_lookback", 20)

    feat = compute_smc_features(df, swing_lookback=swing_lb,
                                liq_lookback=liq_lb, vol_lookback=vol_lb)

    trend = feat["trend"]
    near_low = feat["near_liq_low"]
    near_high = feat["near_liq_high"]
    vol_spike = feat["vol_spike"]
    strong_bull = feat["strong_bull_vol"]
    strong_bear = feat["strong_bear_vol"]
    session = feat["active_session"]

    signals = pd.Series("HOLD", index=df.index)
    # BUY: Uptrend + at support + volume confirmation
    signals[(trend == 1) & near_low & (vol_spike | strong_bull) & session] = "BUY"
    # SELL: Downtrend + at resistance + volume confirmation
    signals[(trend == -1) & near_high & (vol_spike | strong_bear) & session] = "SELL"
    return signals
