"""
Tick Processor — normalizes raw Delta trade messages into Tick objects.
Handles missing fields, deduplication, and out-of-order detection.
"""

from __future__ import annotations
import logging
import time
from collections import deque
from typing import Callable

from .models import Tick, Side

logger = logging.getLogger("delta.ticks")


class TickProcessor:
    """Parse and normalize incoming trade messages from Delta Exchange."""

    def __init__(self, max_history: int = 10_000):
        self._max_history = max_history
        self._ticks: dict[str, deque[Tick]] = {}  # per-symbol tick buffer
        self._last_ts: dict[str, float] = {}  # per-symbol last timestamp
        self._stats = {"total": 0, "errors": 0, "out_of_order": 0}
        self._callbacks: list[Callable[[Tick], None]] = []

    def on_tick(self, callback: Callable[[Tick], None]):
        """Register a callback to fire on each valid tick."""
        self._callbacks.append(callback)

    @property
    def stats(self) -> dict:
        return {**self._stats, "symbols": len(self._ticks)}

    def get_recent_ticks(self, symbol: str, n: int = 100) -> list[Tick]:
        buf = self._ticks.get(symbol, deque())
        return list(buf)[-n:]

    def get_trade_velocity(self, symbol: str, window_sec: float = 60) -> float:
        """Trades per second over the last `window_sec` seconds."""
        buf = self._ticks.get(symbol, deque())
        if not buf:
            return 0.0
        cutoff = time.time() - window_sec
        count = sum(1 for t in buf if t.timestamp >= cutoff)
        return count / window_sec

    async def handle_trades(self, msg: dict):
        """
        Handle an all_trades message from Delta.
        Expected format:
        {
          "type": "all_trades",
          "symbol": "BTCUSD",
          "trades": [{"p": "68000.5", "s": "0.01", "buyer_role": "taker", "T": 1711234567890000}, ...]
        }
        """
        symbol = msg.get("symbol", "")
        trades = msg.get("trades") or msg.get("recent_trades") or []
        if not symbol or not trades:
            return

        if symbol not in self._ticks:
            self._ticks[symbol] = deque(maxlen=self._max_history)

        for raw_trade in trades:
            try:
                tick = self._parse_trade(symbol, raw_trade)
                if tick is None:
                    continue

                # Out-of-order detection
                last = self._last_ts.get(symbol, 0)
                if tick.timestamp < last:
                    self._stats["out_of_order"] += 1

                self._last_ts[symbol] = max(last, tick.timestamp)
                self._ticks[symbol].append(tick)
                self._stats["total"] += 1

                for cb in self._callbacks:
                    try:
                        cb(tick)
                    except Exception:
                        logger.exception("Tick callback error")

            except Exception:
                self._stats["errors"] += 1
                logger.debug("Failed to parse trade: %s", raw_trade, exc_info=True)

    def _parse_trade(self, symbol: str, raw: dict) -> Tick | None:
        """Parse a single raw trade dict into a Tick."""
        # Delta uses various field names depending on channel
        price = self._float(raw.get("p") or raw.get("price") or raw.get("last_price"))
        size = self._float(raw.get("s") or raw.get("size") or raw.get("quantity"))

        if price is None or price <= 0:
            return None
        if size is None or size <= 0:
            size = 0.001  # default small size

        # Timestamp: Delta sends microseconds or ISO strings
        ts_raw = raw.get("T") or raw.get("timestamp") or raw.get("t")
        ts = self._parse_timestamp(ts_raw)

        # Side detection
        buyer_role = raw.get("buyer_role", "")
        side_str = raw.get("side", "")
        if buyer_role == "taker" or side_str == "buy":
            side = Side.BUY
        else:
            side = Side.SELL

        return Tick(symbol=symbol, price=price, size=size, side=side, timestamp=ts)

    @staticmethod
    def _float(val) -> float | None:
        if val is None:
            return None
        try:
            return float(val)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _parse_timestamp(val) -> float:
        if val is None:
            return time.time()
        try:
            ts = float(val)
            # If timestamp is in microseconds (>1e15), convert
            if ts > 1e15:
                return ts / 1e6
            elif ts > 1e12:
                return ts / 1e3
            return ts
        except (ValueError, TypeError):
            return time.time()
