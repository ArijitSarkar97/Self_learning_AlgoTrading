"""
Microstructure feature computation engine.

Computes real-time features from order book snapshots, tick data, and order flow:
- Order book imbalance (multi-level)
- Spread analytics (absolute, bps, z-score)
- Liquidity metrics (depth, resilience)
- Volume features (VWAP deviation, volume spikes)
- Price velocity and acceleration
- EMA-smoothed features

Pipeline position: Order Book + Order Flow → **Feature Engine** → Signal Engine
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from config.logging_config import get_logger
from data.hft import hft_config
from data.hft.order_book import OrderBookSnapshot
from data.hft.order_flow import FlowMetrics
from data.hft.tick_processor import Tick

logger = get_logger(__name__)


@dataclass(slots=True)
class MicroFeatures:
    """Complete microstructure feature vector for a symbol at a point in time."""
    symbol: str
    timestamp: float

    # Spread features
    spread: float
    spread_bps: float
    spread_z_score: float         # Z-score of spread (vs recent history)

    # Order book imbalance
    imbalance_l1: float           # Top-of-book imbalance [-1, 1]
    imbalance_l3: float           # Top 3 levels imbalance
    imbalance_l5: float           # Top 5 levels imbalance
    weighted_imbalance: float     # Depth-weighted imbalance

    # Liquidity
    bid_depth: int
    ask_depth: int
    total_depth: int
    depth_ratio: float            # bid_depth / ask_depth
    liquidity_score: float        # Composite liquidity metric

    # Price features
    mid_price: float
    weighted_mid: float           # Volume-weighted micro-price
    price_velocity: float         # Price change rate (per second)
    price_acceleration: float     # Rate of change of velocity
    price_volatility: float       # Rolling std of mid prices

    # Volume/flow features
    trade_intensity: float        # Trades per second
    net_delta: int                # Net volume delta (buy - sell)
    cumulative_delta: int
    vwap_deviation_bps: float     # (price - VWAP) / VWAP in bps
    volume_spike: float           # Current volume / avg volume ratio

    # EMA features
    ema_imbalance: float          # Smoothed imbalance
    ema_spread: float             # Smoothed spread
    ema_intensity: float          # Smoothed trade intensity

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__slots__}

    def to_vector(self) -> list[float]:
        """Return feature values as a flat list (for ML models)."""
        return [
            self.spread_bps, self.spread_z_score,
            self.imbalance_l1, self.imbalance_l3, self.imbalance_l5,
            self.weighted_imbalance,
            self.depth_ratio, self.liquidity_score,
            self.price_velocity, self.price_acceleration, self.price_volatility,
            self.trade_intensity, float(self.net_delta), float(self.cumulative_delta),
            self.vwap_deviation_bps, self.volume_spike,
            self.ema_imbalance, self.ema_spread, self.ema_intensity,
        ]

    @staticmethod
    def feature_names() -> list[str]:
        return [
            "spread_bps", "spread_z_score",
            "imbalance_l1", "imbalance_l3", "imbalance_l5",
            "weighted_imbalance",
            "depth_ratio", "liquidity_score",
            "price_velocity", "price_acceleration", "price_volatility",
            "trade_intensity", "net_delta", "cumulative_delta",
            "vwap_deviation_bps", "volume_spike",
            "ema_imbalance", "ema_spread", "ema_intensity",
        ]


class SymbolFeatureEngine:
    """Per-symbol feature computation with rolling history."""

    __slots__ = (
        "symbol", "_lookback", "_update_interval_ms", "_ema_spans",
        "_last_update_time", "_mid_prices", "_spreads",
        "_velocities", "_intensities", "_imbalances",
        "_volumes", "_ema_state", "_last_features",
    )

    def __init__(self, symbol: str, lookback: int = 100,
                 update_interval_ms: int = 50, ema_spans: list[int] = None):
        self.symbol = symbol
        self._lookback = lookback
        self._update_interval_ms = update_interval_ms
        self._ema_spans = ema_spans or [5, 10, 20, 50]

        self._last_update_time = 0.0
        self._mid_prices: deque[tuple[float, float]] = deque(maxlen=lookback)  # (ts, price)
        self._spreads: deque[float] = deque(maxlen=lookback)
        self._velocities: deque[float] = deque(maxlen=lookback)
        self._intensities: deque[float] = deque(maxlen=lookback)
        self._imbalances: deque[float] = deque(maxlen=lookback)
        self._volumes: deque[int] = deque(maxlen=lookback)

        # EMA state: {metric_name: smoothed_value}
        self._ema_state: dict[str, float] = {}
        self._last_features: Optional[MicroFeatures] = None

    def compute(
        self,
        snapshot: Optional[OrderBookSnapshot],
        flow: Optional[FlowMetrics],
        tick: Optional[Tick] = None,
    ) -> Optional[MicroFeatures]:
        """
        Compute feature vector from current state.
        Returns None if update interval hasn't elapsed.
        """
        now = time.time()
        elapsed_ms = (now - self._last_update_time) * 1000
        if elapsed_ms < self._update_interval_ms:
            return None

        self._last_update_time = now

        # ── Spread features ─────────────────────────────────────────
        spread = 0.0
        spread_bps = 0.0
        mid_price = 0.0
        weighted_mid = 0.0

        if snapshot:
            spread = snapshot.spread
            spread_bps = snapshot.spread_bps
            mid_price = snapshot.mid_price
            weighted_mid = snapshot.weighted_mid
        elif tick:
            spread = tick.spread
            spread_bps = tick.spread_bps
            mid_price = tick.mid
            weighted_mid = mid_price

        if mid_price > 0:
            self._mid_prices.append((now, mid_price))
        if spread >= 0:
            self._spreads.append(spread)

        spread_z = self._z_score(spread, self._spreads)

        # ── Order book imbalance ────────────────────────────────────
        imb_l1 = 0.0
        imb_l3 = 0.0
        imb_l5 = 0.0
        weighted_imb = 0.0
        bid_depth = 0
        ask_depth = 0

        if snapshot and snapshot.bids and snapshot.asks:
            imb_l1 = self._level_imbalance(snapshot.bids, snapshot.asks, 1)
            imb_l3 = self._level_imbalance(snapshot.bids, snapshot.asks, 3)
            imb_l5 = self._level_imbalance(snapshot.bids, snapshot.asks, 5)
            weighted_imb = self._weighted_imbalance(snapshot.bids, snapshot.asks)
            bid_depth = snapshot.bid_depth
            ask_depth = snapshot.ask_depth

        self._imbalances.append(imb_l1)
        total_depth = bid_depth + ask_depth
        depth_ratio = bid_depth / max(ask_depth, 1)

        # Liquidity score: depth * inverse_spread
        liquidity = total_depth * (1.0 / max(spread_bps, 0.01))

        # ── Price features ──────────────────────────────────────────
        velocity = self._price_velocity()
        self._velocities.append(velocity)
        acceleration = self._compute_acceleration()
        volatility = self._price_volatility()

        # ── Flow features ───────────────────────────────────────────
        trade_intensity = 0.0
        net_delta = 0
        cum_delta = 0
        vwap_dev = 0.0
        vol_spike = 0.0

        if flow:
            trade_intensity = flow.trades_per_second
            net_delta = flow.net_delta
            cum_delta = flow.cumulative_delta

            if flow.vwap > 0 and mid_price > 0:
                vwap_dev = ((mid_price - flow.vwap) / flow.vwap) * 10000

            self._intensities.append(trade_intensity)

            # Volume spike detection
            avg_intensity = (
                sum(self._intensities) / len(self._intensities)
                if self._intensities else 1.0
            )
            vol_spike = trade_intensity / max(avg_intensity, 0.001)

        # ── EMA smoothing ───────────────────────────────────────────
        ema_imb = self._update_ema("imbalance", imb_l1)
        ema_spread = self._update_ema("spread", spread_bps)
        ema_intensity = self._update_ema("intensity", trade_intensity)

        features = MicroFeatures(
            symbol=self.symbol,
            timestamp=now,
            spread=spread,
            spread_bps=spread_bps,
            spread_z_score=spread_z,
            imbalance_l1=imb_l1,
            imbalance_l3=imb_l3,
            imbalance_l5=imb_l5,
            weighted_imbalance=weighted_imb,
            bid_depth=bid_depth,
            ask_depth=ask_depth,
            total_depth=total_depth,
            depth_ratio=depth_ratio,
            liquidity_score=liquidity,
            mid_price=mid_price,
            weighted_mid=weighted_mid,
            price_velocity=velocity,
            price_acceleration=acceleration,
            price_volatility=volatility,
            trade_intensity=trade_intensity,
            net_delta=net_delta,
            cumulative_delta=cum_delta,
            vwap_deviation_bps=vwap_dev,
            volume_spike=vol_spike,
            ema_imbalance=ema_imb,
            ema_spread=ema_spread,
            ema_intensity=ema_intensity,
        )

        self._last_features = features
        return features

    # ── Helper methods ──────────────────────────────────────────────

    @staticmethod
    def _level_imbalance(bids: list, asks: list, n: int) -> float:
        """Compute imbalance over top N levels."""
        bid_qty = sum(b.quantity for b in bids[:n])
        ask_qty = sum(a.quantity for a in asks[:n])
        total = bid_qty + ask_qty
        if total == 0:
            return 0.0
        return (bid_qty - ask_qty) / total

    @staticmethod
    def _weighted_imbalance(bids: list, asks: list) -> float:
        """Distance-weighted imbalance (closer levels weighted more)."""
        if not bids or not asks:
            return 0.0

        mid = (bids[0].price + asks[0].price) / 2
        if mid <= 0:
            return 0.0

        bid_weighted = 0.0
        ask_weighted = 0.0

        for b in bids:
            dist = abs(mid - b.price) / mid
            weight = 1.0 / (1.0 + dist * 100)  # Closer = higher weight
            bid_weighted += b.quantity * weight

        for a in asks:
            dist = abs(a.price - mid) / mid
            weight = 1.0 / (1.0 + dist * 100)
            ask_weighted += a.quantity * weight

        total = bid_weighted + ask_weighted
        if total == 0:
            return 0.0
        return (bid_weighted - ask_weighted) / total

    @staticmethod
    def _z_score(value: float, history: deque) -> float:
        """Compute z-score of value against historical values."""
        if len(history) < 10:
            return 0.0
        vals = list(history)
        mean = sum(vals) / len(vals)
        variance = sum((v - mean) ** 2 for v in vals) / len(vals)
        std = math.sqrt(variance) if variance > 0 else 0.0
        if std < 1e-10:
            return 0.0
        return (value - mean) / std

    def _price_velocity(self) -> float:
        """Price change per second over recent ticks."""
        prices = self._mid_prices
        if len(prices) < 2:
            return 0.0
        ts_old, p_old = prices[-min(10, len(prices))]
        ts_new, p_new = prices[-1]
        dt = ts_new - ts_old
        if dt < 0.001 or p_old <= 0:
            return 0.0
        return ((p_new - p_old) / p_old) * 10000 / dt  # bps per second

    def _compute_acceleration(self) -> float:
        """Rate of change of velocity."""
        if len(self._velocities) < 3:
            return 0.0
        recent = list(self._velocities)[-5:]
        if len(recent) < 2:
            return 0.0
        return recent[-1] - recent[0]

    def _price_volatility(self) -> float:
        """Rolling standard deviation of mid prices (in bps)."""
        if len(self._mid_prices) < 5:
            return 0.0
        prices = [p for _, p in self._mid_prices]
        mean = sum(prices) / len(prices)
        if mean <= 0:
            return 0.0
        variance = sum((p - mean) ** 2 for p in prices) / len(prices)
        std = math.sqrt(variance)
        return (std / mean) * 10000  # In bps

    def _update_ema(self, key: str, value: float, span: int = 20) -> float:
        """Update and return exponential moving average."""
        alpha = 2.0 / (span + 1)
        prev = self._ema_state.get(key, value)
        smoothed = alpha * value + (1 - alpha) * prev
        self._ema_state[key] = smoothed
        return smoothed

    @property
    def latest(self) -> Optional[MicroFeatures]:
        return self._last_features


class FeatureEngine:
    """
    Central feature computation engine.

    Orchestrates per-symbol feature engines and dispatches computed
    feature vectors to registered callbacks (e.g., signal engine, ML model).

    Usage:
        feature_engine = FeatureEngine()
        # Called from the pipeline orchestrator with latest state
        features = feature_engine.update(symbol, snapshot, flow, tick)
    """

    def __init__(self):
        cfg = hft_config.load_config()
        feat_cfg = cfg.get("features", {})

        self._lookback = feat_cfg.get("lookback_ticks", 100)
        self._update_interval_ms = feat_cfg.get("update_interval_ms", 50)
        self._ema_spans = feat_cfg.get("ema_spans", [5, 10, 20, 50])

        self._engines: dict[str, SymbolFeatureEngine] = {}
        self._callbacks: list = []

    def _get_engine(self, symbol: str) -> SymbolFeatureEngine:
        if symbol not in self._engines:
            self._engines[symbol] = SymbolFeatureEngine(
                symbol=symbol,
                lookback=self._lookback,
                update_interval_ms=self._update_interval_ms,
                ema_spans=self._ema_spans,
            )
        return self._engines[symbol]

    def update(
        self,
        symbol: str,
        snapshot: Optional[OrderBookSnapshot] = None,
        flow: Optional[FlowMetrics] = None,
        tick: Optional[Tick] = None,
    ) -> Optional[MicroFeatures]:
        """Compute features for a symbol. Returns None if update interval not met."""
        engine = self._get_engine(symbol)
        features = engine.compute(snapshot, flow, tick)

        if features:
            for cb in self._callbacks:
                try:
                    cb(features)
                except Exception as exc:
                    logger.error("Feature callback error: %s", exc)

        return features

    def register_callback(self, fn) -> None:
        self._callbacks.append(fn)

    def get_features(self, symbol: str) -> Optional[MicroFeatures]:
        engine = self._engines.get(symbol)
        return engine.latest if engine else None

    @property
    def stats(self) -> dict:
        return {
            "symbols": len(self._engines),
            "engines": {
                s: {"has_features": e.latest is not None}
                for s, e in self._engines.items()
            },
        }
