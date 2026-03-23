"""
Candle Engine — builds OHLCV candles from ticks in real-time.
Supports multiple timeframes (1m, 5m, 15m).
Fires callbacks on candle completion.
"""

from __future__ import annotations
import logging
import time
from collections import defaultdict
from typing import Callable

from .models import Tick, Candle

logger = logging.getLogger("delta.candles")

# Callback type: (symbol, timeframe, completed_candle)
CandleCallback = Callable[[str, int, Candle], None]


class CandleEngine:
    """Build and manage real-time candles across symbols and timeframes."""

    def __init__(self, timeframes: list[int] | None = None, max_candles: int = 500):
        self._timeframes = timeframes or [1, 5, 15]
        self._max_candles = max_candles
        # {symbol: {timeframe: [candles]}}
        self._candles: dict[str, dict[int, list[Candle]]] = defaultdict(
            lambda: {tf: [] for tf in self._timeframes}
        )
        # Currently building (incomplete) candle per symbol/tf
        self._building: dict[str, dict[int, Candle | None]] = defaultdict(
            lambda: {tf: None for tf in self._timeframes}
        )
        self._callbacks: list[CandleCallback] = []
        # VWAP accumulators: {(symbol, tf): (price*vol_sum, vol_sum)}
        self._vwap_acc: dict[tuple[str, int], tuple[float, float]] = {}

    def on_candle_complete(self, callback: CandleCallback):
        """Register callback for when a candle completes."""
        self._callbacks.append(callback)

    def process_tick(self, tick: Tick):
        """Update all candles for the tick's symbol."""
        for tf in self._timeframes:
            self._update_candle(tick, tf)

    def get_candles(self, symbol: str, timeframe: int, n: int = 0) -> list[Candle]:
        """Get completed candles. If n=0, return all."""
        candles = self._candles.get(symbol, {}).get(timeframe, [])
        return candles[-n:] if n else candles

    def get_current(self, symbol: str, timeframe: int) -> Candle | None:
        """Get the candle currently being built (incomplete)."""
        return self._building.get(symbol, {}).get(timeframe)

    def get_closes(self, symbol: str, timeframe: int, n: int = 0) -> list[float]:
        """Get close prices of completed candles."""
        candles = self.get_candles(symbol, timeframe, n)
        return [c.close for c in candles]

    # ── Internal ────────────────────────────────────────────────────────

    def _candle_open_time(self, ts: float, tf_minutes: int) -> float:
        """Round timestamp down to candle boundary."""
        tf_sec = tf_minutes * 60
        return (int(ts) // tf_sec) * tf_sec

    def _update_candle(self, tick: Tick, tf: int):
        """Update or create candle for given timeframe."""
        candle_ts = self._candle_open_time(tick.timestamp, tf)
        building = self._building[tick.symbol][tf]

        # Check if we need to close the current candle and start a new one
        if building is not None and building.timestamp < candle_ts:
            self._close_candle(tick.symbol, tf, building)
            building = None

        if building is None:
            # Start new candle
            building = Candle(
                symbol=tick.symbol,
                timeframe=tf,
                timestamp=candle_ts,
                open=tick.price,
                high=tick.price,
                low=tick.price,
                close=tick.price,
                volume=tick.size,
                trades=1,
            )
            self._building[tick.symbol][tf] = building
            self._vwap_acc[(tick.symbol, tf)] = (tick.price * tick.size, tick.size)
        else:
            # Update existing candle
            building.high = max(building.high, tick.price)
            building.low = min(building.low, tick.price)
            building.close = tick.price
            building.volume += tick.size
            building.trades += 1

            # VWAP accumulator
            key = (tick.symbol, tf)
            pv, v = self._vwap_acc.get(key, (0.0, 0.0))
            pv += tick.price * tick.size
            v += tick.size
            self._vwap_acc[key] = (pv, v)
            building.vwap = pv / v if v > 0 else tick.price

    def _close_candle(self, symbol: str, tf: int, candle: Candle):
        """Mark candle as complete and fire callbacks."""
        candle.complete = True

        # Finalize VWAP
        key = (symbol, tf)
        pv, v = self._vwap_acc.get(key, (0.0, 0.0))
        candle.vwap = pv / v if v > 0 else candle.close
        self._vwap_acc.pop(key, None)

        # Store
        candle_list = self._candles[symbol][tf]
        candle_list.append(candle)
        if len(candle_list) > self._max_candles:
            candle_list.pop(0)

        # Fire callbacks
        for cb in self._callbacks:
            try:
                cb(symbol, tf, candle)
            except Exception:
                logger.exception("Candle callback error for %s %dm", symbol, tf)

    async def handle_candlestick(self, msg: dict):
        """
        Handle candlestick_1m messages from Delta as a fallback/supplement.
        Format: {"type": "candlestick_1m", "symbol": "BTCUSD",
                 "open": ..., "high": ..., "low": ..., "close": ..., "volume": ..., "timestamp": ...}
        """
        symbol = msg.get("symbol", "")
        if not symbol:
            return

        try:
            candle = Candle(
                symbol=symbol,
                timeframe=1,
                timestamp=float(msg.get("timestamp", time.time())),
                open=float(msg["open"]),
                high=float(msg["high"]),
                low=float(msg["low"]),
                close=float(msg["close"]),
                volume=float(msg.get("volume", 0)),
                complete=True,
            )
            # Only store if we don't already have this candle from ticks
            existing = self._candles[symbol].get(1, [])
            if not existing or existing[-1].timestamp < candle.timestamp:
                self._close_candle(symbol, 1, candle)
        except (KeyError, ValueError, TypeError):
            logger.debug("Failed to parse candlestick msg: %s", msg)
