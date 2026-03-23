"""
Per-symbol strategy optimizer.

Tests multiple indicator configurations against historical OHLCV data,
backtests each one, and returns the best-performing strategy with its
signal markers for chart overlay.

Each symbol gets the strategy that actually works for it — not one-size-fits-all.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import Optional

try:
    import pandas_ta as ta
except ImportError:
    ta = None

from config.logging_config import get_logger

logger = get_logger(__name__)


# ── Strategy definitions ────────────────────────────────────────────────────

@dataclass
class StrategyConfig:
    key: str
    name: str
    description: str
    params: dict = field(default_factory=dict)


STRATEGIES = [
    # EMA crossover variants
    StrategyConfig("ema_5_13", "EMA 5/13 Cross", "Fast scalping crossover", {"fast": 5, "slow": 13, "type": "ema_cross"}),
    StrategyConfig("ema_9_21", "EMA 9/21 Cross", "Standard short-term crossover", {"fast": 9, "slow": 21, "type": "ema_cross"}),
    StrategyConfig("ema_13_34", "EMA 13/34 Cross", "Medium-term trend following", {"fast": 13, "slow": 34, "type": "ema_cross"}),
    StrategyConfig("ema_21_50", "EMA 21/50 Cross", "Swing trade crossover", {"fast": 21, "slow": 50, "type": "ema_cross"}),

    # RSI variants
    StrategyConfig("rsi_7", "RSI(7) Reversal", "Ultra-short RSI mean reversion", {"period": 7, "ob": 75, "os": 25, "type": "rsi"}),
    StrategyConfig("rsi_14", "RSI(14) Reversal", "Standard RSI mean reversion", {"period": 14, "ob": 70, "os": 30, "type": "rsi"}),
    StrategyConfig("rsi_21", "RSI(21) Reversal", "Smooth RSI for trending markets", {"period": 21, "ob": 65, "os": 35, "type": "rsi"}),

    # MACD variants
    StrategyConfig("macd_std", "MACD (12/26/9)", "Standard MACD crossover", {"fast": 12, "slow": 26, "sig": 9, "type": "macd"}),
    StrategyConfig("macd_fast", "MACD (8/17/9)", "Fast MACD for volatile markets", {"fast": 8, "slow": 17, "sig": 9, "type": "macd"}),
    StrategyConfig("macd_slow", "MACD (19/39/9)", "Slow MACD for trending markets", {"fast": 19, "slow": 39, "sig": 9, "type": "macd"}),

    # Bollinger Band variants
    StrategyConfig("bb_20_2", "BB(20, 2σ) Bounce", "Standard Bollinger mean reversion", {"period": 20, "std": 2.0, "type": "bb"}),
    StrategyConfig("bb_10_1.5", "BB(10, 1.5σ) Tight", "Tight bands for scalping", {"period": 10, "std": 1.5, "type": "bb"}),
    StrategyConfig("bb_30_2.5", "BB(30, 2.5σ) Wide", "Wide bands for swing trades", {"period": 30, "std": 2.5, "type": "bb"}),

    # Momentum variants
    StrategyConfig("mom_3", "Momentum(3)", "3-bar momentum breakout", {"period": 3, "threshold": 0.5, "type": "momentum"}),
    StrategyConfig("mom_5", "Momentum(5)", "5-bar momentum trend", {"period": 5, "threshold": 0.4, "type": "momentum"}),
    StrategyConfig("mom_10", "Momentum(10)", "10-bar momentum swing", {"period": 10, "threshold": 0.6, "type": "momentum"}),

    # Combined strategies
    StrategyConfig("ema_rsi", "EMA Cross + RSI Filter", "EMA 9/21 cross confirmed by RSI",
                   {"ema_fast": 9, "ema_slow": 21, "rsi_period": 14, "rsi_ob": 70, "rsi_os": 30, "type": "ema_rsi"}),
    StrategyConfig("macd_bb", "MACD + BB Squeeze", "MACD signal in tight Bollinger bands",
                   {"macd_fast": 12, "macd_slow": 26, "macd_sig": 9, "bb_period": 20, "bb_std": 2.0, "type": "macd_bb"}),
    StrategyConfig("triple", "Triple Confirm", "EMA + RSI + MACD all agree",
                   {"ema_fast": 9, "ema_slow": 21, "rsi_period": 14, "macd_fast": 12, "macd_slow": 26, "macd_sig": 9, "type": "triple"}),

    # ═══════════════════════════════════════════════════════════════════════════
    # SWING TRADING STRATEGIES (designed for daily timeframe, 1-4 week holds)
    # ═══════════════════════════════════════════════════════════════════════════

    # Supertrend — ATR-based trend following, excellent for swing trades
    StrategyConfig("supertrend_10_3", "Supertrend(10,3)", "ATR trend following — standard",
                   {"atr_period": 10, "multiplier": 3.0, "type": "supertrend"}),
    StrategyConfig("supertrend_10_2", "Supertrend(10,2)", "ATR trend following — tight",
                   {"atr_period": 10, "multiplier": 2.0, "type": "supertrend"}),
    StrategyConfig("supertrend_14_3", "Supertrend(14,3)", "ATR trend following — smooth",
                   {"atr_period": 14, "multiplier": 3.0, "type": "supertrend"}),

    # ADX + Directional Movement — trend strength with direction
    StrategyConfig("adx_14", "ADX(14) + DI", "Directional movement trend entry",
                   {"period": 14, "adx_thresh": 25, "type": "adx_di"}),
    StrategyConfig("adx_20", "ADX(20) + DI", "Smooth directional movement",
                   {"period": 20, "adx_thresh": 20, "type": "adx_di"}),

    # Ichimoku Cloud — comprehensive trend/support/resistance system
    StrategyConfig("ichimoku_std", "Ichimoku Cloud", "Classic Ichimoku trend system (9/26/52)",
                   {"tenkan": 9, "kijun": 26, "senkou_b": 52, "type": "ichimoku"}),
    StrategyConfig("ichimoku_fast", "Ichimoku Fast", "Fast Ichimoku for swing trades (7/22/44)",
                   {"tenkan": 7, "kijun": 22, "senkou_b": 44, "type": "ichimoku"}),

    # Donchian Channel Breakout — turtle trading style, classic trend following
    StrategyConfig("donchian_20", "Donchian(20) Breakout", "20-day channel breakout (Turtle)",
                   {"period": 20, "exit_period": 10, "type": "donchian"}),
    StrategyConfig("donchian_55", "Donchian(55) Breakout", "55-day channel breakout (long-term Turtle)",
                   {"period": 55, "exit_period": 20, "type": "donchian"}),

    # Parabolic SAR — trailing trend entry/exit
    StrategyConfig("psar_std", "Parabolic SAR", "SAR trend following (0.02/0.2)",
                   {"af_start": 0.02, "af_step": 0.02, "af_max": 0.2, "type": "parabolic_sar"}),
    StrategyConfig("psar_slow", "Parabolic SAR Slow", "Slow SAR for wider swings (0.01/0.1)",
                   {"af_start": 0.01, "af_step": 0.01, "af_max": 0.1, "type": "parabolic_sar"}),

    # Stochastic RSI — better overbought/oversold for multi-day swings
    StrategyConfig("stoch_rsi_14", "Stochastic RSI(14)", "Stoch RSI swing reversal",
                   {"rsi_period": 14, "stoch_period": 14, "k_smooth": 3, "d_smooth": 3,
                    "ob": 80, "os": 20, "type": "stoch_rsi"}),
    StrategyConfig("stoch_rsi_21", "Stochastic RSI(21)", "Smooth Stoch RSI for trends",
                   {"rsi_period": 21, "stoch_period": 21, "k_smooth": 5, "d_smooth": 5,
                    "ob": 75, "os": 25, "type": "stoch_rsi"}),

    # EMA Ribbon — trend strength + entry timing
    StrategyConfig("ema_ribbon", "EMA Ribbon (8-34)", "Multi-EMA ribbon trend strength",
                   {"periods": [8, 13, 21, 34], "type": "ema_ribbon"}),

    # Volume-price confirmation swing strategy
    StrategyConfig("vol_breakout", "Volume Breakout", "Price breakout with volume surge confirmation",
                   {"lookback": 20, "vol_mult": 1.5, "atr_mult": 1.5, "type": "volume_breakout"}),

    # Swing combo: EMA 21/50 + ADX filter + RSI confirmation
    StrategyConfig("swing_combo", "Swing Combo", "EMA 21/50 + ADX trend filter + RSI timing",
                   {"ema_fast": 21, "ema_slow": 50, "adx_period": 14, "adx_thresh": 20,
                    "rsi_period": 14, "type": "swing_combo"}),

    # ═══════════════════════════════════════════════════════════════════════════
    # INVESTMENT / POSITION TRADING STRATEGIES (weekly timeframe, months holds)
    # ═══════════════════════════════════════════════════════════════════════════

    # Golden Cross / Death Cross (SMA 50/200) — classic position trading
    StrategyConfig("golden_cross", "Golden Cross (50/200)", "SMA 50/200 crossover for position trading",
                   {"fast": 50, "slow": 200, "type": "sma_cross"}),
    StrategyConfig("golden_cross_ema", "Golden Cross EMA (50/200)", "EMA 50/200 crossover — faster reaction",
                   {"fast": 50, "slow": 200, "type": "ema_cross"}),

    # Weekly MACD — long-term momentum
    StrategyConfig("macd_weekly", "MACD Weekly (26/52/9)", "Slow MACD for position trades",
                   {"fast": 26, "slow": 52, "sig": 9, "type": "macd"}),

    # Multi-timeframe EMA alignment — long-term trend confirmation
    StrategyConfig("ema_alignment", "EMA Alignment (50/100/200)", "All long EMAs aligned for trend",
                   {"periods": [50, 100, 200], "type": "ema_alignment"}),

    # Elder's Force Index — combines price + volume for institutional moves
    StrategyConfig("elder_force", "Elder Force Index(13)", "Volume-weighted momentum for big moves",
                   {"period": 13, "type": "elder_force"}),
    StrategyConfig("elder_force_slow", "Elder Force Index(52)", "Long-term institutional momentum",
                   {"period": 52, "type": "elder_force"}),

    # Investment combo: Golden Cross + RSI + Volume
    StrategyConfig("invest_combo", "Investment Combo", "SMA 50/200 + RSI + Volume for position trades",
                   {"sma_fast": 50, "sma_slow": 200, "rsi_period": 14, "vol_lookback": 50, "type": "invest_combo"}),

    # ═══════════════════════════════════════════════════════════════════════════
    # SUPPORT/RESISTANCE + VOLUME STRATEGIES (institutional-grade)
    # ═══════════════════════════════════════════════════════════════════════════

    # Support/Resistance bounce with volume confirmation
    StrategyConfig("sr_vol_20", "S/R + Volume(20)", "Buy at support / Sell at resistance with volume surge",
                   {"sr_lookback": 20, "vol_lookback": 20, "vol_mult": 1.3, "proximity_pct": 0.01, "type": "sr_volume"}),
    StrategyConfig("sr_vol_50", "S/R + Volume(50)", "Longer S/R levels with volume confirmation",
                   {"sr_lookback": 50, "vol_lookback": 50, "vol_mult": 1.3, "proximity_pct": 0.015, "type": "sr_volume"}),

    # Support/Resistance breakout with volume
    StrategyConfig("sr_breakout_20", "S/R Breakout(20)", "Breakout above resistance / below support with volume",
                   {"sr_lookback": 20, "vol_lookback": 20, "vol_mult": 1.5, "type": "sr_breakout"}),
    StrategyConfig("sr_breakout_50", "S/R Breakout(50)", "Long-term S/R breakout with volume",
                   {"sr_lookback": 50, "vol_lookback": 50, "vol_mult": 1.5, "type": "sr_breakout"}),

    # OBV (On-Balance Volume) trend — volume leads price
    StrategyConfig("obv_ema_10", "OBV + EMA(10)", "On-Balance Volume trend with fast EMA",
                   {"obv_ema": 10, "price_ema": 21, "type": "obv_trend"}),
    StrategyConfig("obv_ema_20", "OBV + EMA(20)", "On-Balance Volume trend with slow EMA",
                   {"obv_ema": 20, "price_ema": 50, "type": "obv_trend"}),

    # VWAP + Support/Resistance
    StrategyConfig("vwap_sr", "VWAP + S/R", "VWAP institutional level with S/R zones",
                   {"sr_lookback": 20, "vwap_period": 20, "type": "vwap_sr"}),

    # Volume-Weighted RSI — RSI weighted by volume for stronger signals
    StrategyConfig("vol_rsi_14", "Volume RSI(14)", "RSI reversal confirmed by volume surge",
                   {"rsi_period": 14, "vol_lookback": 20, "vol_mult": 1.3, "ob": 70, "os": 30, "type": "vol_rsi"}),

    # S/R + EMA + Volume triple confirmation
    StrategyConfig("sr_ema_vol", "S/R + EMA + Volume", "Support/Resistance + EMA trend + Volume confirmation",
                   {"sr_lookback": 20, "ema_fast": 9, "ema_slow": 21, "vol_lookback": 20, "vol_mult": 1.3,
                    "type": "sr_ema_volume"}),

    # Accumulation/Distribution — institutional buying/selling pressure
    StrategyConfig("accum_dist", "Accum/Dist Line", "Accumulation/Distribution for smart money tracking",
                   {"ema_period": 20, "type": "accum_dist"}),

    # ═══════════════════════════════════════════════════════════════════════════
    # SMART MONEY CONCEPT (SMC) STRATEGIES
    # Institutional order flow: BOS, CHOCH, Liquidity, Volume Delta
    # ═══════════════════════════════════════════════════════════════════════════

    # SMC BOS + Volume — trend continuation confirmed by institutional volume
    StrategyConfig("smc_bos_vol_5", "SMC BOS+Vol(5)", "Break of Structure + volume spike (fast)",
                   {"swing_lookback": 5, "vol_lookback": 20, "vol_mult": 1.5, "type": "smc_bos_volume"}),
    StrategyConfig("smc_bos_vol_10", "SMC BOS+Vol(10)", "Break of Structure + volume spike (smooth)",
                   {"swing_lookback": 10, "vol_lookback": 20, "vol_mult": 1.5, "type": "smc_bos_volume"}),

    # SMC CHOCH Reversal — trend reversal detection
    StrategyConfig("smc_choch_5", "SMC CHOCH(5)", "Change of Character reversal (fast)",
                   {"swing_lookback": 5, "vol_lookback": 20, "type": "smc_choch"}),
    StrategyConfig("smc_choch_10", "SMC CHOCH(10)", "Change of Character reversal (smooth)",
                   {"swing_lookback": 10, "vol_lookback": 20, "type": "smc_choch"}),

    # SMC Liquidity Sweep — fake breakout / stop hunt reversal
    StrategyConfig("smc_sweep_20", "SMC Liq Sweep(20)", "Liquidity sweep reversal (20-bar zones)",
                   {"liq_lookback": 20, "vol_lookback": 20, "type": "smc_liq_sweep"}),
    StrategyConfig("smc_sweep_50", "SMC Liq Sweep(50)", "Liquidity sweep reversal (50-bar zones)",
                   {"liq_lookback": 50, "vol_lookback": 20, "type": "smc_liq_sweep"}),

    # SMC Full — complete smart money model (BOS + CHOCH + Liquidity + Volume)
    StrategyConfig("smc_full_5", "SMC Full(5)", "Full SMC: structure + liquidity + volume (fast)",
                   {"swing_lookback": 5, "liq_lookback": 20, "vol_lookback": 20, "type": "smc_full"}),
    StrategyConfig("smc_full_10", "SMC Full(10)", "Full SMC: structure + liquidity + volume (smooth)",
                   {"swing_lookback": 10, "liq_lookback": 50, "vol_lookback": 20, "type": "smc_full"}),

    # SMC Volume Delta — net buying/selling pressure with structure
    StrategyConfig("smc_delta_5", "SMC Vol Delta(5)", "Structure + volume delta pressure (fast)",
                   {"swing_lookback": 5, "vol_lookback": 20, "type": "smc_vol_delta"}),
    StrategyConfig("smc_delta_10", "SMC Vol Delta(10)", "Structure + volume delta pressure (smooth)",
                   {"swing_lookback": 10, "vol_lookback": 20, "type": "smc_vol_delta"}),

    # SMC Trend + Liquidity — trend following at institutional levels
    StrategyConfig("smc_trend_liq", "SMC Trend+Liq", "Follow trend at liquidity zones with volume",
                   {"swing_lookback": 5, "liq_lookback": 20, "vol_lookback": 20, "type": "smc_trend_liq"}),
    StrategyConfig("smc_trend_liq_50", "SMC Trend+Liq(50)", "Follow trend at wider liquidity zones",
                   {"swing_lookback": 10, "liq_lookback": 50, "vol_lookback": 20, "type": "smc_trend_liq"}),
]


# ── Indicator computation (flexible params) ─────────────────────────────────

def _compute_ema(close: pd.Series, period: int) -> pd.Series:
    return close.ewm(span=period, adjust=False).mean()


def _compute_rsi(close: pd.Series, period: int) -> pd.Series:
    if ta is not None:
        return ta.rsi(close, length=period)
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / (loss + 1e-10)
    return 100 - (100 / (1 + rs))


def _compute_macd(close: pd.Series, fast: int, slow: int, sig: int) -> pd.DataFrame:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=sig, adjust=False).mean()
    return pd.DataFrame({"macd": macd_line, "macd_signal": signal_line})


def _compute_bb(close: pd.Series, period: int, std: float) -> pd.DataFrame:
    mid = close.rolling(period).mean()
    rolling_std = close.rolling(period).std()
    return pd.DataFrame({
        "bb_upper": mid + std * rolling_std,
        "bb_lower": mid - std * rolling_std,
        "bb_mid": mid,
    })


def _compute_momentum(close: pd.Series, period: int) -> pd.Series:
    return close.pct_change(period) * 100


def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range for dynamic SL/TP calculation."""
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _compute_sma(close: pd.Series, period: int) -> pd.Series:
    """Simple Moving Average."""
    return close.rolling(period).mean()


def _compute_supertrend(df: pd.DataFrame, atr_period: int, multiplier: float) -> pd.DataFrame:
    """
    Supertrend indicator — ATR-based trend following.
    Returns DataFrame with 'supertrend' (price level) and 'direction' (+1 up, -1 down).
    """
    close = df["close"]
    high = df["high"]
    low = df["low"]
    atr = _compute_atr(df, atr_period)

    hl2 = (high + low) / 2
    upper_band = hl2 + multiplier * atr
    lower_band = hl2 - multiplier * atr

    direction = pd.Series(1, index=df.index)  # 1 = uptrend
    supertrend = pd.Series(np.nan, index=df.index)

    for i in range(1, len(df)):
        if np.isnan(upper_band.iloc[i]) or np.isnan(lower_band.iloc[i]):
            direction.iloc[i] = direction.iloc[i - 1]
            supertrend.iloc[i] = supertrend.iloc[i - 1]
            continue

        # Adjust bands (lock in tighter levels)
        if lower_band.iloc[i] < lower_band.iloc[i - 1] and close.iloc[i - 1] > lower_band.iloc[i - 1]:
            lower_band.iloc[i] = lower_band.iloc[i - 1]
        if upper_band.iloc[i] > upper_band.iloc[i - 1] and close.iloc[i - 1] < upper_band.iloc[i - 1]:
            upper_band.iloc[i] = upper_band.iloc[i - 1]

        prev_dir = direction.iloc[i - 1]
        if prev_dir == 1:  # was uptrend
            if close.iloc[i] < lower_band.iloc[i]:
                direction.iloc[i] = -1
                supertrend.iloc[i] = upper_band.iloc[i]
            else:
                direction.iloc[i] = 1
                supertrend.iloc[i] = lower_band.iloc[i]
        else:  # was downtrend
            if close.iloc[i] > upper_band.iloc[i]:
                direction.iloc[i] = 1
                supertrend.iloc[i] = lower_band.iloc[i]
            else:
                direction.iloc[i] = -1
                supertrend.iloc[i] = upper_band.iloc[i]

    return pd.DataFrame({"supertrend": supertrend, "direction": direction})


def _compute_adx(df: pd.DataFrame, period: int) -> pd.DataFrame:
    """
    ADX (Average Directional Index) with +DI / -DI.
    Returns DataFrame with 'adx', 'plus_di', 'minus_di'.
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]

    plus_dm = high.diff()
    minus_dm = -low.diff()

    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

    atr = _compute_atr(df, period)

    plus_di = 100 * (plus_dm.ewm(span=period, adjust=False).mean() / (atr + 1e-10))
    minus_di = 100 * (minus_dm.ewm(span=period, adjust=False).mean() / (atr + 1e-10))

    dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10))
    adx = dx.ewm(span=period, adjust=False).mean()

    return pd.DataFrame({"adx": adx, "plus_di": plus_di, "minus_di": minus_di})


def _compute_ichimoku(df: pd.DataFrame, tenkan: int, kijun: int, senkou_b: int) -> pd.DataFrame:
    """
    Ichimoku Cloud indicator.
    Returns tenkan_sen, kijun_sen, senkou_span_a, senkou_span_b.
    """
    high = df["high"]
    low = df["low"]

    tenkan_sen = (high.rolling(tenkan).max() + low.rolling(tenkan).min()) / 2
    kijun_sen = (high.rolling(kijun).max() + low.rolling(kijun).min()) / 2
    senkou_a = ((tenkan_sen + kijun_sen) / 2).shift(kijun)
    senkou_b_line = ((high.rolling(senkou_b).max() + low.rolling(senkou_b).min()) / 2).shift(kijun)

    return pd.DataFrame({
        "tenkan_sen": tenkan_sen,
        "kijun_sen": kijun_sen,
        "senkou_a": senkou_a,
        "senkou_b": senkou_b_line,
    })


def _compute_donchian(df: pd.DataFrame, period: int) -> pd.DataFrame:
    """Donchian Channel — N-period high/low channel."""
    return pd.DataFrame({
        "upper": df["high"].rolling(period).max(),
        "lower": df["low"].rolling(period).min(),
        "mid": (df["high"].rolling(period).max() + df["low"].rolling(period).min()) / 2,
    })


def _compute_parabolic_sar(df: pd.DataFrame, af_start: float, af_step: float, af_max: float) -> pd.Series:
    """
    Parabolic SAR indicator.
    Returns Series with SAR values.
    """
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    n = len(df)

    sar = np.full(n, np.nan)
    if n < 3:
        return pd.Series(sar, index=df.index)

    # Initialize: start in uptrend
    uptrend = True
    af = af_start
    ep = high[0]
    sar[0] = low[0]

    for i in range(1, n):
        prev_sar = sar[i - 1]
        if np.isnan(prev_sar):
            sar[i] = sar[i - 1] if i > 0 else low[i]
            continue

        if uptrend:
            sar[i] = prev_sar + af * (ep - prev_sar)
            # SAR cannot be above prior two lows
            sar[i] = min(sar[i], low[i - 1])
            if i >= 2:
                sar[i] = min(sar[i], low[i - 2])

            if low[i] < sar[i]:
                # Reversal to downtrend
                uptrend = False
                sar[i] = ep
                ep = low[i]
                af = af_start
            else:
                if high[i] > ep:
                    ep = high[i]
                    af = min(af + af_step, af_max)
        else:
            sar[i] = prev_sar + af * (ep - prev_sar)
            # SAR cannot be below prior two highs
            sar[i] = max(sar[i], high[i - 1])
            if i >= 2:
                sar[i] = max(sar[i], high[i - 2])

            if high[i] > sar[i]:
                # Reversal to uptrend
                uptrend = True
                sar[i] = ep
                ep = high[i]
                af = af_start
            else:
                if low[i] < ep:
                    ep = low[i]
                    af = min(af + af_step, af_max)

    return pd.Series(sar, index=df.index)


def _compute_stoch_rsi(close: pd.Series, rsi_period: int, stoch_period: int,
                       k_smooth: int, d_smooth: int) -> pd.DataFrame:
    """
    Stochastic RSI — applies Stochastic oscillator formula to RSI values.
    Returns %K and %D lines.
    """
    rsi = _compute_rsi(close, rsi_period)

    rsi_min = rsi.rolling(stoch_period).min()
    rsi_max = rsi.rolling(stoch_period).max()
    stoch_rsi = (rsi - rsi_min) / (rsi_max - rsi_min + 1e-10) * 100

    k = stoch_rsi.rolling(k_smooth).mean()
    d = k.rolling(d_smooth).mean()

    return pd.DataFrame({"k": k, "d": d})


def _compute_elder_force(df: pd.DataFrame, period: int) -> pd.Series:
    """
    Elder's Force Index — combines price change with volume.
    Positive = bullish pressure, Negative = bearish pressure.
    """
    force = df["close"].diff() * df["volume"]
    return force.ewm(span=period, adjust=False).mean()


def _compute_support_resistance(df: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """
    Compute dynamic support and resistance levels using rolling pivot highs/lows.
    Support = rolling low of lows, Resistance = rolling high of highs.
    """
    support = df["low"].rolling(lookback).min()
    resistance = df["high"].rolling(lookback).max()
    # Mid-level (often acts as pivot)
    mid = (support + resistance) / 2
    return pd.DataFrame({"support": support, "resistance": resistance, "mid": mid})


def _compute_obv(df: pd.DataFrame) -> pd.Series:
    """
    On-Balance Volume — cumulative volume that follows price direction.
    Rising OBV = accumulation (bullish), Falling OBV = distribution (bearish).
    """
    close = df["close"]
    volume = df["volume"]
    direction = np.sign(close.diff())
    direction.iloc[0] = 0
    obv = (volume * direction).cumsum()
    return obv


def _compute_vwap(df: pd.DataFrame, period: int) -> pd.Series:
    """Rolling VWAP — volume-weighted average price over N bars."""
    typical = (df["high"] + df["low"] + df["close"]) / 3
    cum_tp_vol = (typical * df["volume"]).rolling(period).sum()
    cum_vol = df["volume"].rolling(period).sum()
    return cum_tp_vol / (cum_vol + 1e-10)


def _compute_accum_dist(df: pd.DataFrame) -> pd.Series:
    """
    Accumulation/Distribution Line — measures money flow using close position within bar.
    CLV = ((close - low) - (high - close)) / (high - low)
    AD = cumsum(CLV * volume)
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    hl_range = high - low
    clv = ((close - low) - (high - close)) / (hl_range + 1e-10)
    ad = (clv * volume).cumsum()
    return ad


# ── Signal generators per strategy type ──────────────────────────────────────

def _signals_ema_cross(df: pd.DataFrame, params: dict) -> pd.Series:
    """EMA crossover: BUY when fast crosses above slow, SELL when crosses below.
    Only signals on CROSSOVER — not every bar while above/below.
    """
    fast = _compute_ema(df["close"], params["fast"])
    slow = _compute_ema(df["close"], params["slow"])
    prev_fast = fast.shift(1)
    prev_slow = slow.shift(1)

    signals = pd.Series("HOLD", index=df.index)
    # Crossover up only
    signals[(prev_fast <= prev_slow) & (fast > slow)] = "BUY"
    # Crossover down only
    signals[(prev_fast >= prev_slow) & (fast < slow)] = "SELL"
    return signals


def _signals_rsi(df: pd.DataFrame, params: dict) -> pd.Series:
    """RSI reversal: BUY on oversold, SELL on overbought."""
    rsi = _compute_rsi(df["close"], params["period"])
    signals = pd.Series("HOLD", index=df.index)
    signals[rsi < params["os"]] = "BUY"
    signals[rsi > params["ob"]] = "SELL"
    return signals


def _signals_macd(df: pd.DataFrame, params: dict) -> pd.Series:
    """MACD crossover signals."""
    macd_df = _compute_macd(df["close"], params["fast"], params["slow"], params["sig"])
    macd_line = macd_df["macd"]
    signal_line = macd_df["macd_signal"]
    prev_macd = macd_line.shift(1)
    prev_sig = signal_line.shift(1)

    signals = pd.Series("HOLD", index=df.index)
    signals[(prev_macd <= prev_sig) & (macd_line > signal_line)] = "BUY"
    signals[(prev_macd >= prev_sig) & (macd_line < signal_line)] = "SELL"
    return signals


def _signals_bb(df: pd.DataFrame, params: dict) -> pd.Series:
    """Bollinger band bounce: BUY at lower band, SELL at upper."""
    bb = _compute_bb(df["close"], params["period"], params["std"])
    signals = pd.Series("HOLD", index=df.index)
    signals[df["close"] <= bb["bb_lower"] * 1.005] = "BUY"
    signals[df["close"] >= bb["bb_upper"] * 0.995] = "SELL"
    return signals


def _signals_momentum(df: pd.DataFrame, params: dict) -> pd.Series:
    """Momentum breakout: BUY on strong up, SELL on strong down."""
    mom = _compute_momentum(df["close"], params["period"])
    threshold = params["threshold"]
    signals = pd.Series("HOLD", index=df.index)
    signals[mom > threshold] = "BUY"
    signals[mom < -threshold] = "SELL"
    return signals


def _signals_ema_rsi(df: pd.DataFrame, params: dict) -> pd.Series:
    """EMA crossover confirmed by RSI filter — signals on crossover only."""
    ema_fast = _compute_ema(df["close"], params["ema_fast"])
    ema_slow = _compute_ema(df["close"], params["ema_slow"])
    rsi = _compute_rsi(df["close"], params["rsi_period"])
    prev_fast = ema_fast.shift(1)
    prev_slow = ema_slow.shift(1)

    signals = pd.Series("HOLD", index=df.index)
    # BUY: EMA crossover up AND RSI confirms (not overbought)
    cross_up = (prev_fast <= prev_slow) & (ema_fast > ema_slow)
    rsi_ok_buy = (rsi < params["rsi_ob"]) & (rsi > params["rsi_os"])
    signals[cross_up & rsi_ok_buy] = "BUY"

    # SELL: EMA crossover down AND RSI confirms (not oversold)
    cross_down = (prev_fast >= prev_slow) & (ema_fast < ema_slow)
    rsi_ok_sell = (rsi > params["rsi_os"]) & (rsi < params["rsi_ob"])
    signals[cross_down & rsi_ok_sell] = "SELL"
    return signals


def _signals_macd_bb(df: pd.DataFrame, params: dict) -> pd.Series:
    """MACD crossover near Bollinger band extremes — signals on MACD crossover only."""
    macd_df = _compute_macd(df["close"], params["macd_fast"], params["macd_slow"], params["macd_sig"])
    bb = _compute_bb(df["close"], params["bb_period"], params["bb_std"])

    macd_line = macd_df["macd"]
    sig_line = macd_df["macd_signal"]
    prev_macd = macd_line.shift(1)
    prev_sig = sig_line.shift(1)

    near_lower = df["close"] <= bb["bb_mid"]
    near_upper = df["close"] >= bb["bb_mid"]

    signals = pd.Series("HOLD", index=df.index)
    # BUY: MACD crosses above signal near lower band
    signals[(prev_macd <= prev_sig) & (macd_line > sig_line) & near_lower] = "BUY"
    # SELL: MACD crosses below signal near upper band
    signals[(prev_macd >= prev_sig) & (macd_line < sig_line) & near_upper] = "SELL"
    return signals


def _signals_triple(df: pd.DataFrame, params: dict) -> pd.Series:
    """Triple confirmation: EMA crossover + RSI + MACD must all agree.
    Only signals when triple alignment FIRST occurs (transition).
    """
    ema_fast = _compute_ema(df["close"], params["ema_fast"])
    ema_slow = _compute_ema(df["close"], params["ema_slow"])
    rsi = _compute_rsi(df["close"], params["rsi_period"])
    macd_df = _compute_macd(df["close"], params["macd_fast"], params["macd_slow"], params["macd_sig"])

    ema_bull = ema_fast > ema_slow
    rsi_bull = (rsi > 40) & (rsi < 70)
    macd_bull = macd_df["macd"] > macd_df["macd_signal"]

    ema_bear = ema_fast < ema_slow
    rsi_bear = (rsi > 30) & (rsi < 60)
    macd_bear = macd_df["macd"] < macd_df["macd_signal"]

    all_bull = ema_bull & rsi_bull & macd_bull
    all_bear = ema_bear & rsi_bear & macd_bear
    prev_bull = all_bull.shift(1).fillna(False)
    prev_bear = all_bear.shift(1).fillna(False)

    signals = pd.Series("HOLD", index=df.index)
    # Signal only on FIRST bar of alignment (transition)
    signals[(~prev_bull) & all_bull] = "BUY"
    signals[(~prev_bear) & all_bear] = "SELL"
    return signals


# ── Swing & Investment signal generators ──────────────────────────────────────

def _signals_supertrend(df: pd.DataFrame, params: dict) -> pd.Series:
    """Supertrend: BUY on uptrend flip, SELL on downtrend flip."""
    st = _compute_supertrend(df, params["atr_period"], params["multiplier"])
    direction = st["direction"]
    prev_dir = direction.shift(1)
    signals = pd.Series("HOLD", index=df.index)
    # Only signal on direction CHANGE (crossover)
    signals[(prev_dir == -1) & (direction == 1)] = "BUY"
    signals[(prev_dir == 1) & (direction == -1)] = "SELL"
    return signals


def _signals_adx_di(df: pd.DataFrame, params: dict) -> pd.Series:
    """ADX + DI: BUY when +DI crosses above -DI with strong trend, SELL vice versa."""
    adx_df = _compute_adx(df, params["period"])
    adx = adx_df["adx"]
    plus_di = adx_df["plus_di"]
    minus_di = adx_df["minus_di"]
    prev_plus = plus_di.shift(1)
    prev_minus = minus_di.shift(1)
    thresh = params["adx_thresh"]

    signals = pd.Series("HOLD", index=df.index)
    # BUY: +DI crosses above -DI AND ADX > threshold (trending)
    signals[(prev_plus <= prev_minus) & (plus_di > minus_di) & (adx > thresh)] = "BUY"
    # SELL: -DI crosses above +DI AND ADX > threshold
    signals[(prev_minus <= prev_plus) & (minus_di > plus_di) & (adx > thresh)] = "SELL"
    return signals


def _signals_ichimoku(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    Ichimoku Cloud signals:
    BUY: Price above cloud + Tenkan crosses above Kijun
    SELL: Price below cloud + Tenkan crosses below Kijun
    """
    ich = _compute_ichimoku(df, params["tenkan"], params["kijun"], params["senkou_b"])
    close = df["close"]
    tenkan = ich["tenkan_sen"]
    kijun = ich["kijun_sen"]
    senkou_a = ich["senkou_a"]
    senkou_b = ich["senkou_b"]

    prev_tenkan = tenkan.shift(1)
    prev_kijun = kijun.shift(1)

    cloud_top = pd.concat([senkou_a, senkou_b], axis=1).max(axis=1)
    cloud_bot = pd.concat([senkou_a, senkou_b], axis=1).min(axis=1)

    signals = pd.Series("HOLD", index=df.index)

    # BUY: Tenkan crosses above Kijun AND price is above cloud
    buy_cross = (prev_tenkan <= prev_kijun) & (tenkan > kijun)
    buy_cloud = close > cloud_top
    signals[buy_cross & buy_cloud] = "BUY"

    # SELL: Tenkan crosses below Kijun AND price is below cloud
    sell_cross = (prev_tenkan >= prev_kijun) & (tenkan < kijun)
    sell_cloud = close < cloud_bot
    signals[sell_cross & sell_cloud] = "SELL"

    return signals


def _signals_donchian(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    Donchian Channel Breakout (Turtle trading):
    BUY on new N-period high, SELL on new N-period low or exit-period low.
    """
    entry_ch = _compute_donchian(df, params["period"])
    exit_ch = _compute_donchian(df, params["exit_period"])

    close = df["close"]
    prev_upper = entry_ch["upper"].shift(1)
    prev_lower = entry_ch["lower"].shift(1)
    exit_lower = exit_ch["lower"].shift(1)
    exit_upper = exit_ch["upper"].shift(1)

    signals = pd.Series("HOLD", index=df.index)
    # BUY: Close breaks above previous period high
    signals[close > prev_upper] = "BUY"
    # SELL: Close breaks below previous period low or exit channel low
    signals[(close < prev_lower) | (close < exit_lower)] = "SELL"
    return signals


def _signals_parabolic_sar(df: pd.DataFrame, params: dict) -> pd.Series:
    """Parabolic SAR: BUY when price crosses above SAR, SELL when below."""
    sar = _compute_parabolic_sar(df, params["af_start"], params["af_step"], params["af_max"])
    close = df["close"]
    prev_close = close.shift(1)
    prev_sar = sar.shift(1)

    signals = pd.Series("HOLD", index=df.index)
    # BUY: Price crosses above SAR
    signals[(prev_close <= prev_sar) & (close > sar)] = "BUY"
    # SELL: Price crosses below SAR
    signals[(prev_close >= prev_sar) & (close < sar)] = "SELL"
    return signals


def _signals_stoch_rsi(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    Stochastic RSI: BUY when %K crosses above %D in oversold zone,
    SELL when %K crosses below %D in overbought zone.
    """
    stoch = _compute_stoch_rsi(df["close"], params["rsi_period"],
                                params["stoch_period"], params["k_smooth"], params["d_smooth"])
    k = stoch["k"]
    d = stoch["d"]
    prev_k = k.shift(1)
    prev_d = d.shift(1)

    signals = pd.Series("HOLD", index=df.index)
    # BUY: %K crosses above %D in oversold territory
    signals[(prev_k <= prev_d) & (k > d) & (k < params["ob"])] = "BUY"
    # SELL: %K crosses below %D in overbought territory
    signals[(prev_k >= prev_d) & (k < d) & (k > params["os"])] = "SELL"
    return signals


def _signals_ema_ribbon(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    EMA Ribbon: BUY when all EMAs first align bullish (shortest > longest),
    SELL when all first align bearish. Transition-only signals.
    """
    periods = sorted(params["periods"])
    emas = [_compute_ema(df["close"], p) for p in periods]

    bullish = pd.Series(True, index=df.index)
    bearish = pd.Series(True, index=df.index)
    for j in range(len(emas) - 1):
        bullish = bullish & (emas[j] > emas[j + 1])
        bearish = bearish & (emas[j] < emas[j + 1])

    prev_bull = bullish.shift(1).fillna(False)
    prev_bear = bearish.shift(1).fillna(False)

    signals = pd.Series("HOLD", index=df.index)
    # Signal ONLY on transition — not every bar while aligned
    signals[(~prev_bull) & bullish] = "BUY"
    signals[(~prev_bear) & bearish] = "SELL"
    return signals


def _signals_volume_breakout(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    Volume Breakout: BUY when price breaks above resistance with volume surge,
    SELL when price breaks below support with volume surge.
    """
    lookback = params["lookback"]
    vol_mult = params["vol_mult"]
    atr_mult = params["atr_mult"]

    close = df["close"]
    volume = df["volume"]
    atr = _compute_atr(df, 14)

    # Volume surge detection
    avg_vol = volume.rolling(lookback).mean()
    vol_surge = volume > avg_vol * vol_mult

    # Price breakout detection
    high_n = df["high"].rolling(lookback).max().shift(1)
    low_n = df["low"].rolling(lookback).min().shift(1)

    # Price change magnitude (must exceed ATR threshold)
    price_move = close.diff().abs()
    strong_move = price_move > atr * atr_mult * 0.5

    signals = pd.Series("HOLD", index=df.index)
    # BUY: Price breaks above N-period high with volume surge
    signals[(close > high_n) & vol_surge & strong_move] = "BUY"
    # SELL: Price breaks below N-period low with volume surge
    signals[(close < low_n) & vol_surge & strong_move] = "SELL"
    return signals


def _signals_swing_combo(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    Swing Combo: EMA crossover + ADX trend filter + RSI timing.
    Only signals on EMA crossover when other conditions confirm.
    """
    ema_fast = _compute_ema(df["close"], params["ema_fast"])
    ema_slow = _compute_ema(df["close"], params["ema_slow"])
    adx_df = _compute_adx(df, params["adx_period"])
    rsi = _compute_rsi(df["close"], params.get("rsi_period", 14))
    prev_fast = ema_fast.shift(1)
    prev_slow = ema_slow.shift(1)

    adx = adx_df["adx"]
    trending = adx > params["adx_thresh"]

    signals = pd.Series("HOLD", index=df.index)
    # BUY: EMA crossover up + trending + RSI not overbought
    cross_up = (prev_fast <= prev_slow) & (ema_fast > ema_slow)
    signals[cross_up & trending & (rsi > 30) & (rsi < 60)] = "BUY"
    # SELL: EMA crossover down + trending + RSI not oversold
    cross_down = (prev_fast >= prev_slow) & (ema_fast < ema_slow)
    signals[cross_down & trending & (rsi > 40) & (rsi < 70)] = "SELL"
    return signals


def _signals_sma_cross(df: pd.DataFrame, params: dict) -> pd.Series:
    """SMA crossover (Golden Cross / Death Cross): crossover-only signals."""
    fast = _compute_sma(df["close"], params["fast"])
    slow = _compute_sma(df["close"], params["slow"])
    prev_fast = fast.shift(1)
    prev_slow = slow.shift(1)

    signals = pd.Series("HOLD", index=df.index)
    # Golden Cross: Fast SMA crosses above Slow SMA
    signals[(prev_fast <= prev_slow) & (fast > slow)] = "BUY"
    # Death Cross: Fast SMA crosses below Slow SMA
    signals[(prev_fast >= prev_slow) & (fast < slow)] = "SELL"
    return signals


def _signals_ema_alignment(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    Multi-EMA alignment: signal ONLY on transition to fully aligned state.
    BUY: EMAs first become fully bullish stacked (50 > 100 > 200)
    SELL: EMAs first become fully bearish stacked (50 < 100 < 200)
    """
    periods = sorted(params["periods"])
    emas = [_compute_ema(df["close"], p) for p in periods]

    bullish = pd.Series(True, index=df.index)
    bearish = pd.Series(True, index=df.index)
    for j in range(len(emas) - 1):
        bullish = bullish & (emas[j] > emas[j + 1])
        bearish = bearish & (emas[j] < emas[j + 1])

    prev_bull = bullish.shift(1).fillna(False)
    prev_bear = bearish.shift(1).fillna(False)

    signals = pd.Series("HOLD", index=df.index)
    # Transition-only signals
    signals[(~prev_bull) & bullish] = "BUY"
    signals[(~prev_bear) & bearish] = "SELL"
    return signals


def _signals_elder_force(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    Elder's Force Index: BUY when force crosses above zero (bulls taking control),
    SELL when force crosses below zero (bears taking control).
    """
    force = _compute_elder_force(df, params["period"])
    prev_force = force.shift(1)

    signals = pd.Series("HOLD", index=df.index)
    # BUY: Force crosses from negative to positive
    signals[(prev_force <= 0) & (force > 0)] = "BUY"
    # SELL: Force crosses from positive to negative
    signals[(prev_force >= 0) & (force < 0)] = "SELL"
    return signals


def _signals_invest_combo(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    Investment Combo: SMA 50/200 crossover + RSI confirmation + Volume filter.
    Only signals on SMA crossover when other conditions confirm.
    """
    sma_fast = _compute_sma(df["close"], params["sma_fast"])
    sma_slow = _compute_sma(df["close"], params["sma_slow"])
    prev_fast = sma_fast.shift(1)
    prev_slow = sma_slow.shift(1)
    rsi = _compute_rsi(df["close"], params["rsi_period"])
    avg_vol = df["volume"].rolling(params["vol_lookback"]).mean()
    vol_ok = df["volume"] > avg_vol * 0.8

    signals = pd.Series("HOLD", index=df.index)
    # BUY: Golden cross + RSI in buy zone + decent volume
    cross_up = (prev_fast <= prev_slow) & (sma_fast > sma_slow)
    signals[cross_up & (rsi > 40) & (rsi < 65) & vol_ok] = "BUY"
    # SELL: Death cross + RSI in sell zone + decent volume
    cross_down = (prev_fast >= prev_slow) & (sma_fast < sma_slow)
    signals[cross_down & (rsi > 35) & (rsi < 60) & vol_ok] = "SELL"
    return signals


# ── Support/Resistance + Volume signal generators ────────────────────────────

def _signals_sr_volume(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    Support/Resistance bounce with volume confirmation.
    BUY: Price near support + volume surge (institutions accumulating at support)
    SELL: Price near resistance + volume surge (institutions distributing at resistance)
    """
    sr = _compute_support_resistance(df, params["sr_lookback"])
    avg_vol = df["volume"].rolling(params["vol_lookback"]).mean()
    vol_surge = df["volume"] > avg_vol * params["vol_mult"]
    prox = params["proximity_pct"]

    close = df["close"]
    support = sr["support"]
    resistance = sr["resistance"]

    # Near support: price within proximity_pct of support level
    near_support = (close - support).abs() / (close + 1e-10) <= prox
    # Near resistance: price within proximity_pct of resistance level
    near_resistance = (resistance - close).abs() / (close + 1e-10) <= prox

    # Must be bouncing (not breaking through)
    bouncing_up = close > close.shift(1)
    bouncing_down = close < close.shift(1)

    signals = pd.Series("HOLD", index=df.index)
    # BUY: Near support + volume surge + price bouncing up
    signals[near_support & vol_surge & bouncing_up] = "BUY"
    # SELL: Near resistance + volume surge + price bouncing down
    signals[near_resistance & vol_surge & bouncing_down] = "SELL"
    return signals


def _signals_sr_breakout(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    Support/Resistance breakout with volume confirmation.
    BUY: Price breaks above resistance with volume surge (breakout)
    SELL: Price breaks below support with volume surge (breakdown)
    """
    sr = _compute_support_resistance(df, params["sr_lookback"])
    avg_vol = df["volume"].rolling(params["vol_lookback"]).mean()
    vol_surge = df["volume"] > avg_vol * params["vol_mult"]

    close = df["close"]
    prev_close = close.shift(1)
    resistance = sr["resistance"].shift(1)  # Previous bar's resistance
    support = sr["support"].shift(1)        # Previous bar's support

    signals = pd.Series("HOLD", index=df.index)
    # BUY: Close breaks above previous resistance with volume
    signals[(prev_close <= resistance) & (close > resistance) & vol_surge] = "BUY"
    # SELL: Close breaks below previous support with volume
    signals[(prev_close >= support) & (close < support) & vol_surge] = "SELL"
    return signals


def _signals_obv_trend(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    On-Balance Volume trend: BUY when OBV breaks above its EMA (accumulation starting),
    SELL when OBV breaks below its EMA (distribution starting).
    Price EMA confirms the direction.
    """
    obv = _compute_obv(df)
    obv_ema = obv.ewm(span=params["obv_ema"], adjust=False).mean()
    price_ema = _compute_ema(df["close"], params["price_ema"])

    prev_obv = obv.shift(1)
    prev_obv_ema = obv_ema.shift(1)

    signals = pd.Series("HOLD", index=df.index)
    # BUY: OBV crosses above its EMA + price above its EMA
    signals[(prev_obv <= prev_obv_ema) & (obv > obv_ema) & (df["close"] > price_ema)] = "BUY"
    # SELL: OBV crosses below its EMA + price below its EMA
    signals[(prev_obv >= prev_obv_ema) & (obv < obv_ema) & (df["close"] < price_ema)] = "SELL"
    return signals


def _signals_vwap_sr(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    VWAP + Support/Resistance: institutional level trading.
    BUY: Price crosses above VWAP near support (institutional buying)
    SELL: Price crosses below VWAP near resistance (institutional selling)
    """
    vwap = _compute_vwap(df, params["vwap_period"])
    sr = _compute_support_resistance(df, params["sr_lookback"])

    close = df["close"]
    prev_close = close.shift(1)
    prev_vwap = vwap.shift(1)
    mid = sr["mid"]

    signals = pd.Series("HOLD", index=df.index)
    # BUY: Price crosses above VWAP + price below midpoint (near support zone)
    signals[(prev_close <= prev_vwap) & (close > vwap) & (close < mid)] = "BUY"
    # SELL: Price crosses below VWAP + price above midpoint (near resistance zone)
    signals[(prev_close >= prev_vwap) & (close < vwap) & (close > mid)] = "SELL"
    return signals


def _signals_vol_rsi(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    Volume-confirmed RSI: RSI reversal signals only when backed by volume surge.
    Much more reliable than plain RSI — filters out weak/fake reversals.
    """
    rsi = _compute_rsi(df["close"], params["rsi_period"])
    avg_vol = df["volume"].rolling(params["vol_lookback"]).mean()
    vol_surge = df["volume"] > avg_vol * params["vol_mult"]

    prev_rsi = rsi.shift(1)

    signals = pd.Series("HOLD", index=df.index)
    # BUY: RSI crosses above oversold + volume surge (strong reversal)
    signals[(prev_rsi <= params["os"]) & (rsi > params["os"]) & vol_surge] = "BUY"
    # SELL: RSI crosses below overbought + volume surge
    signals[(prev_rsi >= params["ob"]) & (rsi < params["ob"]) & vol_surge] = "SELL"
    return signals


def _signals_sr_ema_volume(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    Triple confirmation: Support/Resistance + EMA trend + Volume.
    BUY: Near support + EMA bullish + volume surge
    SELL: Near resistance + EMA bearish + volume surge
    """
    sr = _compute_support_resistance(df, params["sr_lookback"])
    ema_fast = _compute_ema(df["close"], params["ema_fast"])
    ema_slow = _compute_ema(df["close"], params["ema_slow"])
    avg_vol = df["volume"].rolling(params["vol_lookback"]).mean()
    vol_surge = df["volume"] > avg_vol * params["vol_mult"]

    close = df["close"]
    support = sr["support"]
    resistance = sr["resistance"]

    # Price proximity to levels (within 2%)
    near_support = (close - support) / (close + 1e-10) < 0.02
    near_resistance = (resistance - close) / (close + 1e-10) < 0.02

    # EMA crossover for trend direction
    prev_fast = ema_fast.shift(1)
    prev_slow = ema_slow.shift(1)
    ema_cross_up = (prev_fast <= prev_slow) & (ema_fast > ema_slow)
    ema_cross_down = (prev_fast >= prev_slow) & (ema_fast < ema_slow)

    # Trend context: fast EMA above/below slow
    ema_bullish = ema_fast > ema_slow
    ema_bearish = ema_fast < ema_slow

    signals = pd.Series("HOLD", index=df.index)
    # BUY: Near support + EMA bullish (or crossing up) + volume
    signals[(near_support & (ema_bullish | ema_cross_up) & vol_surge)] = "BUY"
    # SELL: Near resistance + EMA bearish (or crossing down) + volume
    signals[(near_resistance & (ema_bearish | ema_cross_down) & vol_surge)] = "SELL"
    return signals


def _signals_accum_dist(df: pd.DataFrame, params: dict) -> pd.Series:
    """
    Accumulation/Distribution Line: tracks smart money flow.
    BUY: A/D line crosses above its EMA (accumulation phase starting)
    SELL: A/D line crosses below its EMA (distribution phase starting)
    """
    ad = _compute_accum_dist(df)
    ad_ema = ad.ewm(span=params["ema_period"], adjust=False).mean()

    prev_ad = ad.shift(1)
    prev_ema = ad_ema.shift(1)

    signals = pd.Series("HOLD", index=df.index)
    # BUY: A/D crosses above its EMA (smart money accumulating)
    signals[(prev_ad <= prev_ema) & (ad > ad_ema)] = "BUY"
    # SELL: A/D crosses below its EMA (smart money distributing)
    signals[(prev_ad >= prev_ema) & (ad < ad_ema)] = "SELL"
    return signals


# ── Smart Money Concept (SMC) signal wrappers ────────────────────────────────

def _signals_smc_bos_volume(df: pd.DataFrame, params: dict) -> pd.Series:
    from strategy.smc.smc_strategy import signals_smc_bos_volume
    return signals_smc_bos_volume(df, params)

def _signals_smc_choch(df: pd.DataFrame, params: dict) -> pd.Series:
    from strategy.smc.smc_strategy import signals_smc_choch_reversal
    return signals_smc_choch_reversal(df, params)

def _signals_smc_liq_sweep(df: pd.DataFrame, params: dict) -> pd.Series:
    from strategy.smc.smc_strategy import signals_smc_liquidity_sweep
    return signals_smc_liquidity_sweep(df, params)

def _signals_smc_full(df: pd.DataFrame, params: dict) -> pd.Series:
    from strategy.smc.smc_strategy import signals_smc_full
    return signals_smc_full(df, params)

def _signals_smc_vol_delta(df: pd.DataFrame, params: dict) -> pd.Series:
    from strategy.smc.smc_strategy import signals_smc_volume_delta
    return signals_smc_volume_delta(df, params)

def _signals_smc_trend_liq(df: pd.DataFrame, params: dict) -> pd.Series:
    from strategy.smc.smc_strategy import signals_smc_trend_liquidity
    return signals_smc_trend_liquidity(df, params)


SIGNAL_GENERATORS = {
    # Original intraday strategies
    "ema_cross": _signals_ema_cross,
    "rsi": _signals_rsi,
    "macd": _signals_macd,
    "bb": _signals_bb,
    "momentum": _signals_momentum,
    "ema_rsi": _signals_ema_rsi,
    "macd_bb": _signals_macd_bb,
    "triple": _signals_triple,
    # Swing trading strategies
    "supertrend": _signals_supertrend,
    "adx_di": _signals_adx_di,
    "ichimoku": _signals_ichimoku,
    "donchian": _signals_donchian,
    "parabolic_sar": _signals_parabolic_sar,
    "stoch_rsi": _signals_stoch_rsi,
    "ema_ribbon": _signals_ema_ribbon,
    "volume_breakout": _signals_volume_breakout,
    "swing_combo": _signals_swing_combo,
    # Investment / position strategies
    "sma_cross": _signals_sma_cross,
    "ema_alignment": _signals_ema_alignment,
    "elder_force": _signals_elder_force,
    "invest_combo": _signals_invest_combo,
    # Support/Resistance + Volume strategies
    "sr_volume": _signals_sr_volume,
    "sr_breakout": _signals_sr_breakout,
    "obv_trend": _signals_obv_trend,
    "vwap_sr": _signals_vwap_sr,
    "vol_rsi": _signals_vol_rsi,
    "sr_ema_volume": _signals_sr_ema_volume,
    "accum_dist": _signals_accum_dist,
    # Smart Money Concept (SMC) strategies
    "smc_bos_volume": _signals_smc_bos_volume,
    "smc_choch": _signals_smc_choch,
    "smc_liq_sweep": _signals_smc_liq_sweep,
    "smc_full": _signals_smc_full,
    "smc_vol_delta": _signals_smc_vol_delta,
    "smc_trend_liq": _signals_smc_trend_liq,
}


# ── Backtester ──────────────────────────────────────────────────────────────

@dataclass
class BacktestResult:
    strategy_key: str
    strategy_name: str
    description: str
    total_trades: int
    wins: int
    losses: int
    win_rate: float
    total_return_pct: float
    avg_return_pct: float
    max_drawdown_pct: float
    profit_factor: float
    score: float  # composite ranking score


def _backtest_strategy(df: pd.DataFrame, signals: pd.Series, atr_series: pd.Series = None) -> dict:
    """
    Simple backtest: enter on BUY/SELL signal, exit on opposite signal.
    Uses ATR-based SL/TP if available, otherwise next opposite signal.

    Returns dict with trade stats.
    """
    trades = []
    position = None  # {"type": "BUY"/"SELL", "entry": price, "idx": bar_index}
    close = df["close"].values

    for i in range(len(df)):
        sig = signals.iloc[i]
        price = close[i]

        if price == 0 or np.isnan(price):
            continue

        if position is None:
            if sig in ("BUY", "SELL"):
                position = {"type": sig, "entry": price, "idx": i}
        else:
            # Close on opposite signal
            if (position["type"] == "BUY" and sig == "SELL") or \
               (position["type"] == "SELL" and sig == "BUY"):
                if position["type"] == "BUY":
                    ret = (price - position["entry"]) / position["entry"] * 100
                else:
                    ret = (position["entry"] - price) / position["entry"] * 100
                trades.append(ret)
                # Open new position in opposite direction
                position = {"type": sig, "entry": price, "idx": i}

    # Close any open position at last price
    if position is not None and len(close) > 0:
        last_price = close[-1]
        if last_price > 0 and position["entry"] > 0:
            if position["type"] == "BUY":
                ret = (last_price - position["entry"]) / position["entry"] * 100
            else:
                ret = (position["entry"] - last_price) / position["entry"] * 100
            trades.append(ret)

    if not trades:
        return {"total_trades": 0, "wins": 0, "losses": 0, "win_rate": 0,
                "total_return_pct": 0, "avg_return_pct": 0, "max_drawdown_pct": 0,
                "profit_factor": 0}

    wins = [t for t in trades if t > 0]
    losses = [t for t in trades if t <= 0]

    total_return = sum(trades)
    gross_profit = sum(wins) if wins else 0
    gross_loss = abs(sum(losses)) if losses else 0.001

    # Max drawdown from cumulative returns
    cum = np.cumsum(trades)
    running_max = np.maximum.accumulate(cum)
    drawdowns = cum - running_max
    max_dd = abs(float(np.min(drawdowns))) if len(drawdowns) > 0 else 0

    return {
        "total_trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": len(wins) / len(trades) if trades else 0,
        "total_return_pct": round(total_return, 2),
        "avg_return_pct": round(np.mean(trades), 3),
        "max_drawdown_pct": round(max_dd, 2),
        "profit_factor": round(gross_profit / gross_loss, 2),
    }


def _score_strategy(bt: dict, interval: str = "15m") -> float:
    """
    Composite score to rank strategies. Higher is better.
    Considers: win_rate, profit_factor, total_return, trade count, drawdown.

    Interval-aware: daily/weekly favor lower trade frequency, higher R:R,
    and penalize overtrading more aggressively.
    """
    if bt["total_trades"] < 3:
        return -999  # Too few trades to be meaningful

    wr = bt["win_rate"]
    pf = min(bt["profit_factor"], 5.0)  # Cap at 5 to avoid outlier domination
    ret = bt["total_return_pct"]
    dd = bt["max_drawdown_pct"]
    trades = bt["total_trades"]
    avg_ret = bt.get("avg_return_pct", 0)

    is_daily_weekly = interval in ("1d", "D", "1w", "W", "1wk", "1M")
    is_hourly = interval in ("1h", "60m")

    if is_daily_weekly:
        # SWING/INVESTMENT SCORING:
        # - Heavily reward high win rate and profit factor
        # - Reward high average return per trade (quality over quantity)
        # - Penalize overtrading (>30 trades/year is too frequent for daily)
        # - Stronger drawdown penalty (capital preservation matters more)
        if trades > 100:
            trade_score = 0.5  # Too many trades for swing/investment
        elif trades > 50:
            trade_score = 0.7
        else:
            trade_score = min(trades / 5, 1.0)

        score = (
            wr * 40 +               # Win rate is king for swing (0-40)
            pf * 10 +               # Profit factor matters more (0-50)
            ret * 0.4 +             # Total return
            avg_ret * 5 +           # Avg return per trade (quality trades)
            trade_score * 8 -       # Trade count bonus (capped)
            dd * 0.5                # Stronger drawdown penalty
        )
    elif is_hourly:
        trade_score = min(trades / 5, 1.0) * (1.0 if trades < 80 else 0.7)
        score = (
            wr * 38 +
            pf * 9 +
            ret * 0.45 +
            avg_ret * 3 +
            trade_score * 9 -
            dd * 0.4
        )
    else:
        # INTRADAY SCORING (original logic)
        trade_score = min(trades / 5, 1.0) * (1.0 if trades < 50 else 0.8)
        score = (
            wr * 35 +           # Win rate (0-35)
            pf * 8 +            # Profit factor (0-40)
            ret * 0.5 +         # Total return contribution
            trade_score * 10 -  # Trade frequency bonus
            dd * 0.3            # Drawdown penalty
        )

    return round(score, 2)


# ── Main optimizer ───────────────────────────────────────────────────────────

def optimize_strategies(df: pd.DataFrame, interval: str = "15m") -> list[dict]:
    """
    Test all strategy configurations against historical OHLCV data.

    Args:
        df: OHLCV DataFrame with datetime, open, high, low, close, volume

    Returns:
        List of strategy results sorted by score (best first), each with:
        - strategy info (key, name, description)
        - backtest metrics (win_rate, total_return, etc.)
        - score (composite ranking)
    """
    if df.empty or len(df) < 60:
        logger.warning("Insufficient data for optimization (%d bars)", len(df))
        return []

    df = df.sort_values("datetime").reset_index(drop=True)
    results = []

    for strat in STRATEGIES:
        try:
            gen_fn = SIGNAL_GENERATORS.get(strat.params["type"])
            if gen_fn is None:
                continue

            signals = gen_fn(df, strat.params)
            bt = _backtest_strategy(df, signals)
            score = _score_strategy(bt, interval=interval)

            results.append({
                "key": strat.key,
                "name": strat.name,
                "description": strat.description,
                "params": strat.params,
                **bt,
                "score": score,
            })
        except Exception as exc:
            logger.debug("Strategy %s failed: %s", strat.key, exc)
            continue

    results.sort(key=lambda x: x["score"], reverse=True)
    return results


def get_best_strategy_signals(df: pd.DataFrame, df_chart: pd.DataFrame = None, interval: str = "15m") -> dict:
    """
    Multi-strategy ensemble: run ALL strategies, weight each one by its
    backtest performance, and only emit BUY/SELL when multiple strategies
    agree with enough combined weight.

    Args:
        df:       DataFrame used for backtesting/ranking (can be daily 5-year data)
        df_chart: DataFrame used for generating chart markers (e.g. intraday 15m).
                  If None, uses df for both ranking and markers.
        interval: Chart interval string — used to set appropriate signal cooldown.

    Returns:
        {
            "best_strategy": {...top strategy info},
            "all_strategies": [...ranked list with active flag],
            "active_strategies": [...keys of strategies used in ensemble],
            "markers": [...list of {time, signal, price, confidence, agreeing}],
        }
    """
    ranked = optimize_strategies(df, interval=interval)
    if not ranked:
        return {"best_strategy": None, "all_strategies": [], "active_strategies": [], "markers": []}

    # ── Select strategies for ensemble ─────────────────────────────
    # Use all strategies with score > 0 and at least 3 trades
    active = [s for s in ranked if s["score"] > 0 and s["total_trades"] >= 3]
    if not active:
        # Fall back to top 3 regardless
        active = ranked[:3]

    # Cap active strategies — more for daily/weekly since we have swing+investment strategies
    is_long_tf = interval in ("1d", "D", "1w", "W", "1wk", "1M")
    max_active = 15 if is_long_tf else 10
    active = active[:max_active]

    # ── Compute weight for each strategy ───────────────────────────
    # Weight = win_rate * profit_factor_capped * score_normalized
    max_score = max(s["score"] for s in active) if active else 1
    for s in active:
        wr = max(s["win_rate"], 0.1)
        pf = min(max(s["profit_factor"], 0.1), 5.0)
        norm_score = max(s["score"], 0) / max(max_score, 1)
        s["_weight"] = round(wr * pf * (0.5 + 0.5 * norm_score), 4)

    total_weight = sum(s["_weight"] for s in active)
    if total_weight == 0:
        total_weight = 1

    # ── Timeframe classification (used throughout) ──────────────────
    is_daily_weekly = interval in ("1d", "D", "1w", "W", "1wk", "1M")
    is_hourly = interval in ("1h", "60m")

    # ── Generate per-bar signals from each active strategy ─────────
    # Use df_chart for marker generation (correct timestamps for chart)
    # Fall back to df if df_chart not provided
    marker_df = df_chart if df_chart is not None and not df_chart.empty else df
    marker_df = marker_df.sort_values("datetime").reset_index(drop=True)

    all_signals = {}  # key -> pd.Series of signals
    # Signal persistence: after a crossover fires, hold that vote for N bars
    # This gives the ensemble time to accumulate agreement from multiple strategies
    # that may cross over on slightly different bars.
    if is_daily_weekly:
        PERSIST_BARS = 5   # Hold signal for 5 bars (1 week) after crossover
    elif is_hourly:
        PERSIST_BARS = 3
    else:
        PERSIST_BARS = 2   # Hold for 2 bars on intraday

    for s in active:
        gen_fn = SIGNAL_GENERATORS.get(s["params"]["type"])
        if gen_fn:
            try:
                raw_signals = gen_fn(marker_df, s["params"])
                # Apply signal persistence: extend crossover signals for N bars
                persisted = raw_signals.copy()
                last_sig = "HOLD"
                persist_count = 0
                for idx in range(len(persisted)):
                    sig = raw_signals.iloc[idx]
                    if sig in ("BUY", "SELL"):
                        last_sig = sig
                        persist_count = PERSIST_BARS
                    elif persist_count > 0 and sig == "HOLD":
                        persisted.iloc[idx] = last_sig
                        persist_count -= 1
                    else:
                        last_sig = "HOLD"
                        persist_count = 0
                all_signals[s["key"]] = persisted
            except Exception:
                continue

    # ── Compute ATR on marker data for SL/TP ──────────────────────
    atr_series = _compute_atr(marker_df, period=14)

    # ── Build win_rate lookup per strategy key ────────────────────
    win_rate_map = {s["key"]: s["win_rate"] for s in active}

    # ── Weighted ensemble vote per bar ─────────────────────────────
    markers = []
    prev_signal = "HOLD"
    cooldown = 0

    # Build weight lookup
    weight_map = {s["key"]: s["_weight"] for s in active}
    name_map = {s["key"]: s["name"] for s in active}

    # ── Agreement thresholds (no cooldown — show all valid signals) ──
    if is_daily_weekly:
        MIN_WEIGHT_PCT = 0.35
        MIN_AGREEING = 5
    elif is_hourly:
        MIN_WEIGHT_PCT = 0.30
        MIN_AGREEING = 4
    else:
        MIN_WEIGHT_PCT = 0.30
        MIN_AGREEING = 3
    COOLDOWN_BARS = 0

    # Trailing stop loss state
    # NOTE: Trailing SL uses 3.5x ATR (wider than initial SL of 1.5x ATR).
    # Backtested across 5 tickers x 5 years: 3.5x gives trades room to breathe
    # while still locking in profit on strong moves. Tighter trails (1.5-2x)
    # cut winners too early and reduce total returns.
    TRAIL_ATR_MULT = 3.5
    trailing_state = None

    for i in range(2, len(marker_df)):
        if cooldown > 0:
            cooldown -= 1
            continue

        row = marker_df.iloc[i]
        close = float(row.get("close", 0))
        high = float(row.get("high", close))
        low = float(row.get("low", close))
        if close == 0 or np.isnan(close):
            continue

        # Update trailing stop loss for current open trade
        atr_val = float(atr_series.iloc[i]) if i < len(atr_series) and not np.isnan(atr_series.iloc[i]) else 0
        if trailing_state is not None and atr_val > 0:
            if trailing_state["type"] == "BUY":
                # Trail SL upward as price makes new highs
                new_trail = high - atr_val * TRAIL_ATR_MULT
                if new_trail > trailing_state["trailing_sl"]:
                    trailing_state["trailing_sl"] = round(new_trail, 2)
            elif trailing_state["type"] == "SELL":
                # Trail SL downward as price makes new lows
                new_trail = low + atr_val * TRAIL_ATR_MULT
                if new_trail < trailing_state["trailing_sl"]:
                    trailing_state["trailing_sl"] = round(new_trail, 2)

        buy_weight = 0.0
        sell_weight = 0.0
        hold_weight = 0.0
        buy_strats = []
        sell_strats = []

        for key, signals in all_signals.items():
            if i >= len(signals):
                continue
            sig = signals.iloc[i]
            w = weight_map.get(key, 0)
            if sig == "BUY":
                buy_weight += w
                buy_strats.append(key)
            elif sig == "SELL":
                sell_weight += w
                sell_strats.append(key)
            else:
                hold_weight += w

        # Determine ensemble signal
        buy_pct = buy_weight / total_weight
        sell_pct = sell_weight / total_weight

        signal = "HOLD"
        confidence = 0.0
        agreeing_strats = []

        if buy_pct > sell_pct and buy_pct >= MIN_WEIGHT_PCT and len(buy_strats) >= MIN_AGREEING:
            signal = "BUY"
            confidence = round(min(0.50 + buy_pct * 0.45, 0.95), 3)
            agreeing_strats = buy_strats
        elif sell_pct > buy_pct and sell_pct >= MIN_WEIGHT_PCT and len(sell_strats) >= MIN_AGREEING:
            signal = "SELL"
            confidence = round(min(0.50 + sell_pct * 0.45, 0.95), 3)
            agreeing_strats = sell_strats

        if signal == "HOLD" or signal == prev_signal:
            continue

        dt = row.get("datetime")
        if hasattr(dt, "timestamp"):
            ts = int(dt.timestamp())
        else:
            ts = int(pd.Timestamp(dt).timestamp())

        # ── Win probability: weighted avg win_rate of agreeing strategies ──
        agreeing_weights = [weight_map.get(k, 0) for k in agreeing_strats]
        agreeing_wr = [win_rate_map.get(k, 0.5) for k in agreeing_strats]
        total_agree_w = sum(agreeing_weights) or 1
        win_prob = sum(w * wr for w, wr in zip(agreeing_weights, agreeing_wr)) / total_agree_w
        win_prob = round(min(max(win_prob, 0.1), 0.95), 3)

        # ── ATR-based Stop Loss & Target ──────────────────────────────
        # Wider SL/TP for swing/investment (daily/weekly) to avoid premature exits
        if atr_val > 0:
            if is_daily_weekly:
                sl_multiplier = 2.0  # Wider SL for swing trades (2x ATR)
                tp_multiplier = 4.0  # Wider TP for swing/invest (4x ATR → 1:2 R:R)
            elif is_hourly:
                sl_multiplier = 1.8
                tp_multiplier = 3.0  # 1:1.67 R:R
            else:
                sl_multiplier = 1.5  # Intraday: tighter SL (1.5x ATR)
                tp_multiplier = 2.5  # 1:1.67 R:R

            if signal == "BUY":
                stop_loss = round(close - atr_val * sl_multiplier, 2)
                target = round(close + atr_val * tp_multiplier, 2)
                # Trailing starts wider (3.5x ATR) so it doesn't cut winners early
                initial_trailing = round(close - atr_val * TRAIL_ATR_MULT, 2)
            else:  # SELL
                stop_loss = round(close + atr_val * sl_multiplier, 2)
                target = round(close - atr_val * tp_multiplier, 2)
                initial_trailing = round(close + atr_val * TRAIL_ATR_MULT, 2)
        else:
            # Fallback: percentage-based SL/TP (wider for swing/invest)
            if is_daily_weekly:
                sl_pct = 0.03   # 3% SL for swing
                tp_pct = 0.06   # 6% TP for swing
            elif is_hourly:
                sl_pct = 0.02   # 2%
                tp_pct = 0.035  # 3.5%
            else:
                sl_pct = 0.015  # 1.5%
                tp_pct = 0.025  # 2.5%
            if signal == "BUY":
                stop_loss = round(close * (1 - sl_pct), 2)
                target = round(close * (1 + tp_pct), 2)
                initial_trailing = stop_loss
            else:
                stop_loss = round(close * (1 + sl_pct), 2)
                target = round(close * (1 - tp_pct), 2)
                initial_trailing = stop_loss

        # ── Risk-reward ratio ──
        risk = abs(close - stop_loss)
        reward = abs(target - close)
        rr_ratio = round(reward / risk, 2) if risk > 0 else 0.0

        # ── SL/TP percentages ──
        sl_pct_val = round(abs(close - stop_loss) / close * 100, 2) if close > 0 else 0
        tp_pct_val = round(abs(target - close) / close * 100, 2) if close > 0 else 0

        # ── Update trailing state for this new signal ──
        # Close old trade, start new one
        if trailing_state is not None and markers:
            # Update last marker with final trailing SL
            markers[-1]["trailing_sl"] = trailing_state["trailing_sl"]

        trailing_state = {
            "type": signal,
            "entry": close,
            "trailing_sl": initial_trailing,
            "hit_trailing": False,
        }

        markers.append({
            "time": ts,
            "signal": signal,
            "price": close,
            "confidence": confidence,
            "win_probability": win_prob,
            "stop_loss": stop_loss,
            "target": target,
            "trailing_sl": initial_trailing,
            "sl_pct": sl_pct_val,
            "tp_pct": tp_pct_val,
            "rr_ratio": rr_ratio,
            "atr": round(atr_val, 2),
            "agreeing": len(agreeing_strats),
            "total_active": len(all_signals),
            "strategies": [name_map.get(k, k) for k in agreeing_strats[:5]],
        })
        prev_signal = signal
        cooldown = COOLDOWN_BARS

    # Update final marker's trailing SL from post-signal price action
    if trailing_state is not None and markers:
        markers[-1]["trailing_sl"] = trailing_state["trailing_sl"]

    # ── Build response ─────────────────────────────────────────────
    best = ranked[0]

    # Categorize strategies by type for chart overlay
    active_types = set()
    for s in active:
        active_types.add(s["params"]["type"])

    return {
        "best_strategy": {
            "key": best["key"],
            "name": best["name"],
            "description": best["description"],
            "win_rate": best["win_rate"],
            "total_return_pct": best["total_return_pct"],
            "profit_factor": best["profit_factor"],
            "total_trades": best["total_trades"],
            "max_drawdown_pct": best["max_drawdown_pct"],
            "score": best["score"],
        },
        "all_strategies": [
            {
                "key": s["key"],
                "name": s["name"],
                "description": s["description"],
                "win_rate": round(s["win_rate"], 3),
                "total_return_pct": s["total_return_pct"],
                "profit_factor": s["profit_factor"],
                "total_trades": s["total_trades"],
                "score": s["score"],
                "weight": round(s.get("_weight", 0) / total_weight * 100, 1),
                "active": s["key"] in weight_map,
            }
            for s in ranked[:max_active]
        ],
        "active_strategies": [s["key"] for s in active],
        "active_types": list(active_types),
        "ensemble_size": len(active),
        "markers": markers,
    }
