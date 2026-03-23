"""
Strategy Engine — hybrid trend + momentum + volume + order flow signal generator.
Evaluates multiple conditions and produces a combined signal with confidence.
"""

from __future__ import annotations
import logging
import time

from .models import Features, Signal, SignalType
from .config import StrategyConfig

logger = logging.getLogger("delta.strategy")


class StrategyEngine:
    """
    Hybrid strategy combining:
    1. Trend: EMA crossover
    2. Momentum: RSI confirmation
    3. Volume: Spike detection
    4. Order flow: Book imbalance
    """

    def __init__(self, cfg: StrategyConfig):
        self._cfg = cfg
        self._last_signals: dict[str, Signal] = {}
        self._signal_count = 0

    @property
    def signal_count(self) -> int:
        return self._signal_count

    def get_last_signal(self, symbol: str) -> Signal | None:
        return self._last_signals.get(symbol)

    def evaluate(self, features: Features) -> Signal:
        """
        Evaluate all conditions and produce a signal.
        Returns LONG, SHORT, or FLAT with confidence score.
        """
        scores = {
            "trend": self._eval_trend(features),
            "momentum": self._eval_momentum(features),
            "volume": self._eval_volume(features),
            "order_flow": self._eval_order_flow(features),
        }

        # Weighted combination
        weights = {"trend": 0.35, "momentum": 0.25, "volume": 0.15, "order_flow": 0.25}
        weighted_score = sum(scores[k] * weights[k] for k in scores)

        # Determine signal type
        if weighted_score >= 0.5:
            sig_type = SignalType.LONG
            confidence = min(weighted_score, 1.0)
        elif weighted_score <= -0.5:
            sig_type = SignalType.SHORT
            confidence = min(abs(weighted_score), 1.0)
        else:
            sig_type = SignalType.FLAT
            confidence = 1.0 - abs(weighted_score)

        # Build reason string
        reasons = []
        if scores["trend"] > 0:
            reasons.append("EMA_BULL")
        elif scores["trend"] < 0:
            reasons.append("EMA_BEAR")
        if scores["momentum"] > 0:
            reasons.append("RSI_BULL")
        elif scores["momentum"] < 0:
            reasons.append("RSI_BEAR")
        if scores["volume"] != 0:
            reasons.append("VOL_SPIKE")
        if abs(scores["order_flow"]) > 0:
            reasons.append(f"FLOW_{'BID' if scores['order_flow'] > 0 else 'ASK'}")

        signal = Signal(
            symbol=features.symbol,
            type=sig_type,
            price=features.price,
            confidence=confidence,
            timestamp=time.time(),
            features=features,
            reason=" + ".join(reasons) if reasons else "NO_SIGNAL",
        )

        if sig_type != SignalType.FLAT:
            self._signal_count += 1
            logger.info(
                "SIGNAL %s %s @ %.2f conf=%.2f [%s]",
                signal.symbol, signal.type.value, signal.price, signal.confidence, signal.reason,
            )

        self._last_signals[features.symbol] = signal
        return signal

    # ── Condition Evaluators ────────────────────────────────────────────

    def _eval_trend(self, f: Features) -> float:
        """EMA crossover trend. Returns [-1, 1]."""
        if f.ema_fast == 0 or f.ema_slow == 0:
            return 0.0

        # Distance between EMAs as percentage of price
        diff_pct = (f.ema_fast - f.ema_slow) / f.price * 100 if f.price > 0 else 0

        if f.ema_fast > f.ema_slow:
            return min(diff_pct / 0.5, 1.0)   # Normalize: 0.5% diff → full score
        elif f.ema_fast < f.ema_slow:
            return max(diff_pct / 0.5, -1.0)
        return 0.0

    def _eval_momentum(self, f: Features) -> float:
        """RSI momentum confirmation. Returns [-1, 1]."""
        if f.rsi >= self._cfg.rsi_bull:
            # Scale from rsi_bull(55) to 75 → 0 to 1
            return min((f.rsi - self._cfg.rsi_bull) / 20, 1.0)
        elif f.rsi <= self._cfg.rsi_bear:
            # Scale from rsi_bear(45) to 25 → 0 to -1
            return max((f.rsi - self._cfg.rsi_bear) / 20, -1.0)
        return 0.0

    def _eval_volume(self, f: Features) -> float:
        """Volume spike adds conviction. Returns [-1, 0, 1]."""
        if not f.volume_spike:
            return 0.0
        # Volume spike aligns with trend direction
        if f.ema_fast > f.ema_slow:
            return 1.0
        elif f.ema_fast < f.ema_slow:
            return -1.0
        return 0.0

    def _eval_order_flow(self, f: Features) -> float:
        """Order book imbalance. Returns [-1, 1]."""
        if abs(f.ob_imbalance) < self._cfg.imbalance_threshold:
            return 0.0

        # Normalize imbalance: threshold → 1.0
        score = f.ob_imbalance / self._cfg.imbalance_threshold
        return max(min(score, 1.0), -1.0)
