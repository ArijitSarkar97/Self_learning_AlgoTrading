"""
Feature Engine — computes technical indicators from candles and order book.
EMA, RSI, VWAP, ATR, volume metrics, order book features, trade velocity.
All computations use numpy for speed.
"""

from __future__ import annotations
import logging
import numpy as np
from typing import Optional

from .models import Candle, Features, OrderBook
from .config import StrategyConfig

logger = logging.getLogger("delta.features")


class FeatureEngine:
    """Compute trading features from candle history and order book state."""

    def __init__(self, cfg: StrategyConfig):
        self._cfg = cfg
        self._last_features: dict[str, Features] = {}

    def get_features(self, symbol: str) -> Features | None:
        return self._last_features.get(symbol)

    def compute(
        self,
        symbol: str,
        candles: list[Candle],
        order_book: Optional[OrderBook] = None,
        trade_velocity: float = 0.0,
    ) -> Features | None:
        """
        Compute all features from candle history + order book.
        Requires at least ema_slow + 1 candles.
        """
        min_candles = self._cfg.ema_slow + 1
        if len(candles) < min_candles:
            return None

        closes = np.array([c.close for c in candles], dtype=np.float64)
        highs = np.array([c.high for c in candles], dtype=np.float64)
        lows = np.array([c.low for c in candles], dtype=np.float64)
        volumes = np.array([c.volume for c in candles], dtype=np.float64)

        price = closes[-1]

        # EMAs
        ema_fast = self._ema(closes, self._cfg.ema_fast)
        ema_slow = self._ema(closes, self._cfg.ema_slow)

        # RSI
        rsi = self._rsi(closes, self._cfg.rsi_period)

        # VWAP (session: use all available candles)
        vwap = self._vwap(closes, volumes)

        # ATR
        atr = self._atr(highs, lows, closes, period=14)

        # Volume metrics
        vol_ma = float(np.mean(volumes[-20:])) if len(volumes) >= 20 else float(np.mean(volumes))
        current_vol = float(volumes[-1])
        volume_spike = current_vol > vol_ma * self._cfg.volume_spike if vol_ma > 0 else False

        # Order book features
        ob_imbalance = 0.0
        ob_spread_bps = 0.0
        depth_ratio = 1.0
        if order_book and order_book.bids and order_book.asks:
            ob_imbalance = order_book.imbalance
            ob_spread_bps = order_book.spread_bps
            depth_ratio = order_book.depth_ratio

        features = Features(
            symbol=symbol,
            timestamp=candles[-1].timestamp,
            price=price,
            ema_fast=ema_fast,
            ema_slow=ema_slow,
            rsi=rsi,
            vwap=vwap,
            atr=atr,
            volume_ma=vol_ma,
            volume_spike=volume_spike,
            ob_imbalance=ob_imbalance,
            ob_spread_bps=ob_spread_bps,
            depth_ratio=depth_ratio,
            trade_velocity=trade_velocity,
        )
        self._last_features[symbol] = features
        return features

    # ── Indicator Implementations ───────────────────────────────────────

    @staticmethod
    def _ema(data: np.ndarray, period: int) -> float:
        """Exponential Moving Average — final value."""
        if len(data) < period:
            return float(np.mean(data))
        k = 2.0 / (period + 1)
        ema = float(data[0])
        for val in data[1:]:
            ema = val * k + ema * (1 - k)
        return ema

    @staticmethod
    def _rsi(closes: np.ndarray, period: int = 14) -> float:
        """Relative Strength Index."""
        if len(closes) < period + 1:
            return 50.0
        deltas = np.diff(closes)
        gains = np.where(deltas > 0, deltas, 0.0)
        losses = np.where(deltas < 0, -deltas, 0.0)

        # Wilder smoothing
        avg_gain = float(np.mean(gains[:period]))
        avg_loss = float(np.mean(losses[:period]))

        for i in range(period, len(gains)):
            avg_gain = (avg_gain * (period - 1) + gains[i]) / period
            avg_loss = (avg_loss * (period - 1) + losses[i]) / period

        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

    @staticmethod
    def _vwap(closes: np.ndarray, volumes: np.ndarray) -> float:
        """Volume-Weighted Average Price."""
        total_vol = np.sum(volumes)
        if total_vol == 0:
            return float(closes[-1])
        return float(np.sum(closes * volumes) / total_vol)

    @staticmethod
    def _atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> float:
        """Average True Range."""
        if len(closes) < 2:
            return float(highs[-1] - lows[-1]) if len(highs) > 0 else 0.0

        # True range components
        hl = highs[1:] - lows[1:]
        hc = np.abs(highs[1:] - closes[:-1])
        lc = np.abs(lows[1:] - closes[:-1])
        tr = np.maximum(hl, np.maximum(hc, lc))

        if len(tr) < period:
            return float(np.mean(tr))

        # Wilder smoothing
        atr = float(np.mean(tr[:period]))
        for i in range(period, len(tr)):
            atr = (atr * (period - 1) + tr[i]) / period
        return atr
