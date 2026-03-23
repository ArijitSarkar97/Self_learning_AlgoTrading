"""
Microstructure-based HFT signal generator.

Generates BUY/SELL signals from microstructure features using rule-based
logic. Each signal includes confidence, reason, and feature snapshot.

Pipeline position: Feature Engine → **Signal Engine** → Execution / Logging
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

from config.logging_config import get_logger
from data.hft import hft_config
from data.hft.microstructure_features import MicroFeatures

logger = get_logger(__name__)


@dataclass(slots=True)
class HFTSignal:
    """Generated trading signal with metadata."""
    symbol: str
    timestamp: float
    side: str              # "BUY" or "SELL"
    confidence: float      # 0.0 to 1.0
    reason: str            # Human-readable reason
    signal_type: str       # Category: "imbalance", "momentum", "liquidity", "composite"

    # Feature snapshot at signal time
    mid_price: float
    spread_bps: float
    imbalance: float
    net_delta: int
    trade_intensity: float
    price_velocity: float

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__slots__}

    def log_line(self) -> str:
        return (
            f"{self.timestamp:.3f} | {self.symbol:20s} | {self.side:4s} "
            f"| conf={self.confidence:.2f} | type={self.signal_type:10s} "
            f"| mid={self.mid_price:.2f} | spread={self.spread_bps:.1f}bps "
            f"| imb={self.imbalance:+.3f} | delta={self.net_delta:+d} "
            f"| {self.reason}"
        )


class SignalRule:
    """Base class for signal generation rules."""

    def __init__(self, name: str, signal_type: str):
        self.name = name
        self.signal_type = signal_type

    def evaluate(self, features: MicroFeatures) -> Optional[HFTSignal]:
        raise NotImplementedError


class ImbalanceRule(SignalRule):
    """
    Order book imbalance signal.

    Fires when order book is heavily skewed in one direction,
    suggesting imminent price move toward the heavier side.
    """

    def __init__(self, threshold: float = 0.3):
        super().__init__("imbalance", "imbalance")
        self._threshold = threshold

    def evaluate(self, f: MicroFeatures) -> Optional[HFTSignal]:
        # Use weighted imbalance for more robust signal
        imb = f.weighted_imbalance
        if abs(imb) < self._threshold:
            return None

        side = "BUY" if imb > 0 else "SELL"
        confidence = min(abs(imb), 1.0)

        # Boost confidence if EMA confirms direction
        if (side == "BUY" and f.ema_imbalance > 0) or \
           (side == "SELL" and f.ema_imbalance < 0):
            confidence = min(confidence * 1.2, 1.0)

        return HFTSignal(
            symbol=f.symbol, timestamp=f.timestamp, side=side,
            confidence=confidence, signal_type=self.signal_type,
            reason=f"OB imbalance {imb:+.3f} (threshold {self._threshold})",
            mid_price=f.mid_price, spread_bps=f.spread_bps,
            imbalance=imb, net_delta=f.net_delta,
            trade_intensity=f.trade_intensity, price_velocity=f.price_velocity,
        )


class MomentumRule(SignalRule):
    """
    Price velocity + volume delta momentum signal.

    Fires when price is moving fast in one direction with confirming
    volume delta (buyers/sellers driving the move).
    """

    def __init__(self, velocity_threshold: float = 5.0):
        super().__init__("momentum", "momentum")
        self._vel_threshold = velocity_threshold

    def evaluate(self, f: MicroFeatures) -> Optional[HFTSignal]:
        vel = f.price_velocity
        if abs(vel) < self._vel_threshold:
            return None

        side = "BUY" if vel > 0 else "SELL"

        # Check volume delta confirms direction
        delta_confirms = (side == "BUY" and f.net_delta > 0) or \
                         (side == "SELL" and f.net_delta < 0)

        if not delta_confirms:
            return None  # No signal if delta diverges from price

        confidence = min(abs(vel) / (self._vel_threshold * 3), 1.0)

        # Boost for high trade intensity
        if f.trade_intensity > 2.0:
            confidence = min(confidence * 1.15, 1.0)

        return HFTSignal(
            symbol=f.symbol, timestamp=f.timestamp, side=side,
            confidence=confidence, signal_type=self.signal_type,
            reason=f"Momentum vel={vel:+.2f}bps/s delta={f.net_delta:+d}",
            mid_price=f.mid_price, spread_bps=f.spread_bps,
            imbalance=f.imbalance_l1, net_delta=f.net_delta,
            trade_intensity=f.trade_intensity, price_velocity=vel,
        )


class SpreadRule(SignalRule):
    """
    Spread widening/narrowing signal.

    Wide spreads with strong imbalance suggest a directional move
    is imminent (market makers pulling liquidity).
    """

    def __init__(self, spread_z_threshold: float = 2.0):
        super().__init__("spread", "liquidity")
        self._z_threshold = spread_z_threshold

    def evaluate(self, f: MicroFeatures) -> Optional[HFTSignal]:
        if f.spread_z_score < self._z_threshold:
            return None  # Spread not unusually wide

        # Direction from imbalance
        if abs(f.weighted_imbalance) < 0.15:
            return None  # No clear direction

        side = "BUY" if f.weighted_imbalance > 0 else "SELL"
        confidence = min(f.spread_z_score / (self._z_threshold * 2), 0.8)

        return HFTSignal(
            symbol=f.symbol, timestamp=f.timestamp, side=side,
            confidence=confidence, signal_type=self.signal_type,
            reason=f"Spread widening z={f.spread_z_score:.1f} imb={f.weighted_imbalance:+.3f}",
            mid_price=f.mid_price, spread_bps=f.spread_bps,
            imbalance=f.weighted_imbalance, net_delta=f.net_delta,
            trade_intensity=f.trade_intensity, price_velocity=f.price_velocity,
        )


class VolumeSpikeRule(SignalRule):
    """
    Volume spike signal.

    Sudden surge in trading activity with directional delta
    suggests informed trading / block order.
    """

    def __init__(self, spike_threshold: float = 3.0):
        super().__init__("volume_spike", "momentum")
        self._spike_threshold = spike_threshold

    def evaluate(self, f: MicroFeatures) -> Optional[HFTSignal]:
        if f.volume_spike < self._spike_threshold:
            return None

        if f.net_delta == 0:
            return None

        side = "BUY" if f.net_delta > 0 else "SELL"
        confidence = min(f.volume_spike / (self._spike_threshold * 2), 0.9)

        return HFTSignal(
            symbol=f.symbol, timestamp=f.timestamp, side=side,
            confidence=confidence, signal_type=self.signal_type,
            reason=f"Volume spike {f.volume_spike:.1f}x delta={f.net_delta:+d}",
            mid_price=f.mid_price, spread_bps=f.spread_bps,
            imbalance=f.imbalance_l1, net_delta=f.net_delta,
            trade_intensity=f.trade_intensity, price_velocity=f.price_velocity,
        )


class CompositeRule(SignalRule):
    """
    Composite signal combining multiple weak signals.

    When multiple features agree on direction but none individually
    crosses threshold, their combination may still be actionable.
    """

    def __init__(self, min_agreement: int = 3):
        super().__init__("composite", "composite")
        self._min_agreement = min_agreement

    def evaluate(self, f: MicroFeatures) -> Optional[HFTSignal]:
        buy_votes = 0
        sell_votes = 0
        reasons = []

        # Imbalance vote
        if f.weighted_imbalance > 0.15:
            buy_votes += 1
            reasons.append("imb+")
        elif f.weighted_imbalance < -0.15:
            sell_votes += 1
            reasons.append("imb-")

        # Velocity vote
        if f.price_velocity > 2.0:
            buy_votes += 1
            reasons.append("vel+")
        elif f.price_velocity < -2.0:
            sell_votes += 1
            reasons.append("vel-")

        # Delta vote
        if f.net_delta > 0:
            buy_votes += 1
            reasons.append("delta+")
        elif f.net_delta < 0:
            sell_votes += 1
            reasons.append("delta-")

        # EMA imbalance vote
        if f.ema_imbalance > 0.1:
            buy_votes += 1
            reasons.append("ema+")
        elif f.ema_imbalance < -0.1:
            sell_votes += 1
            reasons.append("ema-")

        # VWAP deviation vote
        if f.vwap_deviation_bps > 5:
            buy_votes += 1
            reasons.append("vwap+")
        elif f.vwap_deviation_bps < -5:
            sell_votes += 1
            reasons.append("vwap-")

        max_votes = max(buy_votes, sell_votes)
        if max_votes < self._min_agreement:
            return None

        side = "BUY" if buy_votes > sell_votes else "SELL"
        confidence = min(max_votes / 5.0, 0.85)

        return HFTSignal(
            symbol=f.symbol, timestamp=f.timestamp, side=side,
            confidence=confidence, signal_type=self.signal_type,
            reason=f"Composite [{','.join(reasons)}] votes={max_votes}",
            mid_price=f.mid_price, spread_bps=f.spread_bps,
            imbalance=f.weighted_imbalance, net_delta=f.net_delta,
            trade_intensity=f.trade_intensity, price_velocity=f.price_velocity,
        )


class HFTSignalEngine:
    """
    Central signal engine — evaluates rules and manages cooldowns.

    Register as a FeatureEngine callback:
        feature_engine.register_callback(signal_engine.on_features)
    """

    def __init__(self):
        cfg = hft_config.load_config()
        sig_cfg = cfg.get("signals", {})

        self._min_confidence = sig_cfg.get("min_confidence", 0.6)
        self._cooldown_ms = sig_cfg.get("cooldown_ms", 500)

        # Initialize rules from config
        self._rules: list[SignalRule] = [
            ImbalanceRule(threshold=sig_cfg.get("imbalance_threshold", 0.3)),
            MomentumRule(velocity_threshold=sig_cfg.get("velocity_threshold", 5.0)),
            SpreadRule(spread_z_threshold=sig_cfg.get("spread_z_threshold", 2.0)),
            VolumeSpikeRule(spike_threshold=3.0),
            CompositeRule(min_agreement=3),
        ]

        self._last_signal_time: dict[str, float] = {}  # per-symbol cooldown
        self._signals: deque[HFTSignal] = deque(maxlen=10000)
        self._callbacks: list = []
        self._signal_count = 0

    def on_features(self, features: MicroFeatures) -> list[HFTSignal]:
        """
        Evaluate all rules against features.
        Returns list of signals that passed confidence and cooldown filters.
        """
        symbol = features.symbol
        now = features.timestamp

        # Cooldown check
        last = self._last_signal_time.get(symbol, 0)
        if (now - last) * 1000 < self._cooldown_ms:
            return []

        fired: list[HFTSignal] = []

        for rule in self._rules:
            try:
                signal = rule.evaluate(features)
                if signal and signal.confidence >= self._min_confidence:
                    fired.append(signal)
            except Exception as exc:
                logger.error("Rule %s error: %s", rule.name, exc)

        if not fired:
            return []

        # Take highest confidence signal
        best = max(fired, key=lambda s: s.confidence)
        self._signals.append(best)
        self._last_signal_time[symbol] = now
        self._signal_count += 1

        logger.info("SIGNAL: %s", best.log_line())

        for cb in self._callbacks:
            try:
                cb(best)
            except Exception as exc:
                logger.error("Signal callback error: %s", exc)

        return [best]

    def register_callback(self, fn) -> None:
        self._callbacks.append(fn)

    def get_recent_signals(self, n: int = 50) -> list[HFTSignal]:
        signals = self._signals
        start = max(0, len(signals) - n)
        return list(signals)[start:]

    def get_signals_for_symbol(self, symbol: str, n: int = 20) -> list[HFTSignal]:
        return [s for s in self._signals if s.symbol == symbol][-n:]

    @property
    def stats(self) -> dict:
        return {
            "total_signals": self._signal_count,
            "recent_signals": len(self._signals),
            "rules": len(self._rules),
            "symbols_with_signals": len(self._last_signal_time),
        }
