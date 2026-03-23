"""
HybridStrategy — Core Signal Logic
====================================
Implements the six-layer signal generation pipeline:

  Layer 1 : Trend detection      (EMA20/50 + VWAP)
  Layer 2 : Momentum confirmation (RSI + MACD crossover)
  Layer 3 : Volume/order-flow    (spike + directional delta)
  Layer 4 : Volatility filter    (ATR > rolling average)
  Layer 5 : ML probability gate  (RandomForest > 0.65)
  Layer 6 : Risk-adjusted sizing  (ATR stop-loss → Kelly/fixed-fraction)

Entry rules
-----------
BUY  : trend=BULL  AND momentum=BULL  AND volume_spike AND ATR>avg AND ML≥0.65
SELL : trend=BEAR  AND momentum=BEAR  AND volume_spike AND ATR>avg AND ML≥0.65

Exit rules
----------
Stop-loss  : entry ± 1.5 × ATR
Take-profit: entry ± 3.0 × ATR   (2:1 R:R)
Trailing   : move stop by ATR each bar once price moves in favour
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .feature_engine import FeatureEngine

logger = logging.getLogger(__name__)

# ── Signal constants ──────────────────────────────────────────────────────────
BUY  = "BUY"
SELL = "SELL"
HOLD = "HOLD"

RSI_BULL_THRESHOLD  = 55.0
RSI_BEAR_THRESHOLD  = 45.0
ML_MIN_PROBABILITY  = 0.65
ATR_SL_MULT         = 1.5
ATR_TP_MULT         = 3.0
ATR_TRAIL_MULT      = 1.5


@dataclass
class TradeSignal:
    """Complete signal packet emitted by the strategy."""

    signal:          str    = HOLD
    confidence:      float  = 0.0
    entry_price:     float  = 0.0
    stop_loss:       float  = 0.0
    take_profit:     float  = 0.0
    position_size:   float  = 0.0   # % of capital
    atr:             float  = 0.0
    rsi:             float  = 0.0
    macd_hist:       float  = 0.0
    vwap:            float  = 0.0
    volume_ratio:    float  = 0.0
    ml_probability:  float  = 0.0
    filters_passed:  list   = field(default_factory=list)
    filters_failed:  list   = field(default_factory=list)
    rationale:       str    = ""

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class HybridInstitutionalStrategy:
    """
    Production-grade hybrid intraday strategy.

    Parameters
    ----------
    feature_engine : FeatureEngine  Pre-configured feature computer
    ml_filter      : MLFilter | None  Trained ML probability gate
    atr_sl_mult    : float   Stop-loss = entry ± atr_sl_mult × ATR
    atr_tp_mult    : float   Take-profit = entry ± atr_tp_mult × ATR
    ml_min_prob    : float   Minimum ML probability to allow trade
    rsi_bull       : float   RSI threshold for bullish momentum
    rsi_bear       : float   RSI threshold for bearish momentum
    """

    def __init__(
        self,
        feature_engine: Optional[FeatureEngine] = None,
        ml_filter=None,
        atr_sl_mult: float = ATR_SL_MULT,
        atr_tp_mult: float = ATR_TP_MULT,
        ml_min_prob: float = ML_MIN_PROBABILITY,
        rsi_bull: float    = RSI_BULL_THRESHOLD,
        rsi_bear: float    = RSI_BEAR_THRESHOLD,
    ) -> None:
        self.fe          = feature_engine or FeatureEngine()
        self.ml          = ml_filter
        self.atr_sl_mult = atr_sl_mult
        self.atr_tp_mult = atr_tp_mult
        self.ml_min_prob = ml_min_prob
        self.rsi_bull    = rsi_bull
        self.rsi_bear    = rsi_bear

    # ── Primary API ───────────────────────────────────────────────────────────

    def generate(self, df_raw: pd.DataFrame) -> TradeSignal:
        """
        Run the full signal pipeline on the latest bar of a raw OHLCV DataFrame.

        Returns a ``TradeSignal`` (signal=HOLD if any layer vetoes).
        """
        if df_raw is None or len(df_raw) < self.fe.ema_slow + 10:
            logger.debug("Not enough bars (%d) for warm-up", len(df_raw) if df_raw is not None else 0)
            return TradeSignal(rationale="Insufficient data")

        df = self.fe.compute_all(df_raw)
        if df.empty:
            return TradeSignal(rationale="Feature computation returned empty DataFrame")

        row = df.iloc[-1]
        return self._evaluate_row(row, df)

    def generate_series(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        """
        Vectorised signal generation for backtesting.
        Returns ``df`` with 'signal', 'entry', 'sl', 'tp', 'ml_prob' columns.
        """
        df = self.fe.compute_all(df_raw)
        if df.empty:
            return df

        signals, entries, sls, tps, probs = [], [], [], [], []

        feat_cols = self.fe.feature_cols
        for i in range(len(df)):
            row   = df.iloc[i]
            # ML probability from slice up to and including row i
            ml_prob = 0.5
            if self.ml is not None:
                try:
                    feats = row[feat_cols].values.reshape(1, -1)
                    ml_prob = float(self.ml.predict_probability(feats))
                except Exception:
                    ml_prob = 0.5

            sig = self._signal_for_row(row, ml_prob)
            entry = float(row["close"])
            atr   = float(row[self.fe.atr_col])
            if sig == BUY:
                sl = entry - self.atr_sl_mult * atr
                tp = entry + self.atr_tp_mult * atr
            elif sig == SELL:
                sl = entry + self.atr_sl_mult * atr
                tp = entry - self.atr_tp_mult * atr
            else:
                sl = tp = entry

            signals.append(sig)
            entries.append(entry)
            sls.append(sl)
            tps.append(tp)
            probs.append(ml_prob)

        df = df.copy()
        df["signal"]   = signals
        df["entry"]    = entries
        df["sl"]       = sls
        df["tp"]       = tps
        df["ml_prob"]  = probs
        return df

    # ── Layer evaluations ─────────────────────────────────────────────────────

    def _evaluate_row(self, row: pd.Series, df: pd.DataFrame) -> TradeSignal:
        """Full evaluation for the latest bar — returns rich TradeSignal."""
        sig  = TradeSignal()
        passed, failed = [], []

        # Layer 1 — Trend
        trend = self._trend(row)
        if trend != HOLD:
            passed.append(f"trend={trend}")
        else:
            failed.append("trend=NEUTRAL")

        # Layer 2 — Momentum
        momentum, mom_dir = self._momentum(row)
        if momentum:
            passed.append(f"momentum={mom_dir}")
        else:
            failed.append(f"momentum=FAIL (RSI={row[self.fe.rsi_col]:.1f})")

        # Layer 3 — Volume/Order-Flow
        volume_ok = bool(row.get("volume_spike", 0))
        if volume_ok:
            passed.append(f"volume_spike (ratio={row.get('volume_ratio',0):.2f}x)")
        else:
            failed.append(f"volume=NO_SPIKE (ratio={row.get('volume_ratio',0):.2f}x)")

        # Layer 4 — Volatility / ATR
        atr_ok = bool(row.get("atr_above_avg", 0))
        if atr_ok:
            passed.append("atr_above_avg")
        else:
            failed.append("atr=LOW_VOLATILITY")

        # Layer 5 — ML
        ml_prob = 0.5
        if self.ml is not None:
            try:
                feats   = row[self.fe.feature_cols].values.reshape(1, -1)
                ml_prob = float(self.ml.predict_probability(feats))
            except Exception as exc:
                logger.debug("ML predict failed: %s", exc)
        ml_ok = ml_prob >= self.ml_min_prob
        if ml_ok:
            passed.append(f"ml_prob={ml_prob:.2f}")
        else:
            failed.append(f"ml_prob={ml_prob:.2f}<{self.ml_min_prob}")

        # ── Combine all layers ────────────────────────────────────────────────
        directions_agree = (trend == BUY and mom_dir == BUY) or (trend == SELL and mom_dir == SELL)
        all_pass = directions_agree and momentum and volume_ok and atr_ok and ml_ok

        if all_pass and trend in (BUY, SELL):
            final_signal = trend
        else:
            final_signal = HOLD

        # ── Compute entry / SL / TP ───────────────────────────────────────────
        entry = float(row["close"])
        atr   = float(row[self.fe.atr_col])
        if final_signal == BUY:
            sl = entry - self.atr_sl_mult * atr
            tp = entry + self.atr_tp_mult * atr
        elif final_signal == SELL:
            sl = entry + self.atr_sl_mult * atr
            tp = entry - self.atr_tp_mult * atr
        else:
            sl = tp = entry

        # Confidence: proportion of layers passed out of 5
        confidence = len([p for p in passed if any(x in p for x in ["trend", "momentum", "volume", "atr", "ml"])]) / 5.0

        sig.signal         = final_signal
        sig.confidence     = round(confidence, 3)
        sig.entry_price    = round(entry, 2)
        sig.stop_loss      = round(sl, 2)
        sig.take_profit    = round(tp, 2)
        sig.atr            = round(atr, 4)
        sig.rsi            = round(float(row.get(self.fe.rsi_col, 0)), 2)
        sig.macd_hist      = round(float(row.get("macd_hist", 0)), 4)
        sig.vwap           = round(float(row.get("vwap", 0)), 2)
        sig.volume_ratio   = round(float(row.get("volume_ratio", 0)), 3)
        sig.ml_probability = round(ml_prob, 3)
        sig.filters_passed = passed
        sig.filters_failed = failed
        sig.rationale      = (
            f"{final_signal} | conf={confidence:.0%} | "
            f"RSI={sig.rsi} | MACD={sig.macd_hist:+.4f} | "
            f"vol={sig.volume_ratio:.2f}x | ml={ml_prob:.2f}"
        )
        return sig

    def _signal_for_row(self, row: pd.Series, ml_prob: float) -> str:
        """Lightweight signal check used in vectorised backtest loop."""
        trend       = self._trend(row)
        momentum, m = self._momentum(row)
        vol_ok      = bool(row.get("volume_spike", 0))
        atr_ok      = bool(row.get("atr_above_avg", 0))
        ml_ok       = ml_prob >= self.ml_min_prob

        if not (momentum and vol_ok and atr_ok and ml_ok):
            return HOLD
        if trend == BUY and m == BUY:
            return BUY
        if trend == SELL and m == SELL:
            return SELL
        return HOLD

    # ── Layer sub-evaluators ──────────────────────────────────────────────────

    def _trend(self, row: pd.Series) -> str:
        """
        Layer 1 — Trend Detection.

        Rules
        -----
        BULL : EMA_fast > EMA_slow  AND  price > VWAP
        BEAR : EMA_fast < EMA_slow  AND  price < VWAP
        """
        ema_f = float(row.get(self.fe.ema_fast_col, 0))
        ema_s = float(row.get(self.fe.ema_slow_col, 0))
        close = float(row.get("close", 0))
        vwap  = float(row.get("vwap", close))

        if ema_f > ema_s and close > vwap:
            return BUY
        if ema_f < ema_s and close < vwap:
            return SELL
        return HOLD

    def _momentum(self, row: pd.Series) -> tuple[bool, str]:
        """
        Layer 2 — Momentum Confirmation.

        Rules
        -----
        BULL : RSI > 55  AND  MACD histogram > 0 (or bullish crossover)
        BEAR : RSI < 45  AND  MACD histogram < 0 (or bearish crossover)
        """
        rsi      = float(row.get(self.fe.rsi_col, 50))
        macd_h   = float(row.get("macd_hist", 0))
        macd_x   = int(row.get("macd_cross", 0))

        bull_rsi = rsi > self.rsi_bull
        bear_rsi = rsi < self.rsi_bear
        bull_mac = macd_h > 0 or macd_x == 1
        bear_mac = macd_h < 0 or macd_x == -1

        if bull_rsi and bull_mac:
            return True, BUY
        if bear_rsi and bear_mac:
            return True, SELL
        return False, HOLD

    # ── Trailing stop logic ───────────────────────────────────────────────────

    @staticmethod
    def update_trailing_stop(
        signal: str,
        current_price: float,
        current_stop: float,
        atr: float,
        trail_mult: float = ATR_TRAIL_MULT,
    ) -> float:
        """
        Move the trailing stop upward (BUY) or downward (SELL) using ATR.

        For a BUY trade: new_stop = max(old_stop, price - trail_mult × ATR)
        For a SELL trade: new_stop = min(old_stop, price + trail_mult × ATR)
        """
        if signal == BUY:
            candidate = current_price - trail_mult * atr
            return max(current_stop, candidate)
        if signal == SELL:
            candidate = current_price + trail_mult * atr
            return min(current_stop, candidate)
        return current_stop
