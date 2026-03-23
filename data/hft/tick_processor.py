"""
High-performance tick data processor.

Parses raw WebSocket messages into structured Tick objects,
handles out-of-order ticks, and maintains per-symbol tick buffers.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Callable

from config.logging_config import get_logger

logger = get_logger(__name__)


@dataclass(slots=True)
class Tick:
    """Immutable tick record — uses __slots__ for minimal memory."""
    symbol: str
    timestamp: float          # Unix epoch seconds (exchange time)
    ltp: float                # Last traded price
    volume: int               # Cumulative volume
    open: float = 0.0
    high: float = 0.0
    low: float = 0.0
    close: float = 0.0       # Previous close
    bid: float = 0.0
    ask: float = 0.0
    bid_qty: int = 0
    ask_qty: int = 0
    last_qty: int = 0        # Last trade quantity
    change_pct: float = 0.0
    recv_time: float = 0.0   # Local receive timestamp (for latency)

    @property
    def mid(self) -> float:
        if self.bid > 0 and self.ask > 0:
            return (self.bid + self.ask) / 2
        return self.ltp

    @property
    def spread(self) -> float:
        if self.bid > 0 and self.ask > 0:
            return self.ask - self.bid
        return 0.0

    @property
    def spread_bps(self) -> float:
        if self.mid > 0:
            return (self.spread / self.mid) * 10000
        return 0.0

    @property
    def latency_ms(self) -> float:
        if self.recv_time > 0 and self.timestamp > 0:
            return (self.recv_time - self.timestamp) * 1000
        return -1.0


class TickBuffer:
    """
    Per-symbol circular buffer of ticks.
    Thread-safe via deque. O(1) append, O(1) access by index.
    """
    __slots__ = ("symbol", "_buffer", "_max_size", "_tick_count",
                 "_last_volume", "_volume_deltas")

    def __init__(self, symbol: str, max_size: int = 50000):
        self.symbol = symbol
        self._buffer: deque[Tick] = deque(maxlen=max_size)
        self._max_size = max_size
        self._tick_count = 0
        self._last_volume = 0
        self._volume_deltas: deque[int] = deque(maxlen=max_size)

    def add(self, tick: Tick) -> int:
        """Add tick, compute incremental volume. Returns trade volume."""
        trade_vol = 0
        if self._last_volume > 0 and tick.volume > self._last_volume:
            trade_vol = tick.volume - self._last_volume
        self._last_volume = tick.volume

        self._volume_deltas.append(trade_vol)
        self._buffer.append(tick)
        self._tick_count += 1
        return trade_vol

    @property
    def latest(self) -> Optional[Tick]:
        return self._buffer[-1] if self._buffer else None

    @property
    def count(self) -> int:
        return len(self._buffer)

    @property
    def total_ticks(self) -> int:
        return self._tick_count

    def get_last_n(self, n: int) -> list[Tick]:
        """Get last N ticks (most recent first)."""
        buf = self._buffer
        start = max(0, len(buf) - n)
        return list(buf)[start:]

    def get_ticks_since(self, timestamp: float) -> list[Tick]:
        """Get all ticks since a timestamp."""
        result = []
        for tick in reversed(self._buffer):
            if tick.timestamp < timestamp:
                break
            result.append(tick)
        result.reverse()
        return result

    def get_volume_deltas(self, n: int) -> list[int]:
        """Get last N volume deltas."""
        d = self._volume_deltas
        start = max(0, len(d) - n)
        return list(d)[start:]

    def prices(self, n: int = 0) -> list[float]:
        """Get LTP values. n=0 returns all."""
        ticks = self.get_last_n(n) if n > 0 else list(self._buffer)
        return [t.ltp for t in ticks]

    def clear(self):
        self._buffer.clear()
        self._volume_deltas.clear()
        self._tick_count = 0
        self._last_volume = 0


class TickProcessor:
    """
    Central tick processing engine.

    Parses raw Fyers WebSocket messages into Tick objects,
    routes to per-symbol buffers, and dispatches to callbacks.
    """

    def __init__(self, max_buffer: int = 50000):
        self._buffers: dict[str, TickBuffer] = {}
        self._max_buffer = max_buffer
        self._callbacks: list[Callable[[Tick, int], None]] = []
        self._stats = {
            "total_ticks": 0,
            "parse_errors": 0,
            "out_of_order": 0,
        }

    def register_callback(self, fn: Callable[[Tick, int], None]):
        """Register callback: fn(tick, trade_volume) called on each tick."""
        self._callbacks.append(fn)

    def get_buffer(self, symbol: str) -> TickBuffer:
        """Get or create buffer for a symbol."""
        if symbol not in self._buffers:
            self._buffers[symbol] = TickBuffer(symbol, self._max_buffer)
        return self._buffers[symbol]

    def process_message(self, msg: dict) -> Optional[Tick]:
        """
        Parse a Fyers WebSocket SymbolUpdate message into a Tick.

        Expected Fyers FyersDataSocket message format:
            {
                "symbol": "NSE:RELIANCE-EQ",
                "ltp": 2450.5,
                "open_price": 2440.0,
                "high_price": 2460.0,
                "low_price": 2430.0,
                "prev_close_price": 2435.0,
                "vol_traded_today": 5000000,
                "last_traded_qty": 100,
                "bid_price": 2450.0,
                "ask_price": 2450.5,
                "bid_size": 500,
                "ask_size": 300,
                "ch": 15.5,
                "chp": 0.64,
                "exch_feed_time": 1679900000,
                "type": "sf" / "if" / "dp"
            }
        """
        recv_time = time.time()
        self._stats["total_ticks"] += 1

        try:
            symbol = msg.get("symbol", "")
            if not symbol:
                self._stats["parse_errors"] += 1
                return None

            tick = Tick(
                symbol=symbol,
                timestamp=msg.get("exch_feed_time", msg.get("timestamp", recv_time)),
                ltp=float(msg.get("ltp", 0)),
                volume=int(msg.get("vol_traded_today", msg.get("volume", 0))),
                open=float(msg.get("open_price", msg.get("open", 0))),
                high=float(msg.get("high_price", msg.get("high", 0))),
                low=float(msg.get("low_price", msg.get("low", 0))),
                close=float(msg.get("prev_close_price", msg.get("close", 0))),
                bid=float(msg.get("bid_price", msg.get("bid", 0))),
                ask=float(msg.get("ask_price", msg.get("ask", 0))),
                bid_qty=int(msg.get("bid_size", msg.get("bid_qty", 0))),
                ask_qty=int(msg.get("ask_size", msg.get("ask_qty", 0))),
                last_qty=int(msg.get("last_traded_qty", msg.get("last_qty", 0))),
                change_pct=float(msg.get("chp", msg.get("change_pct", 0))),
                recv_time=recv_time,
            )

            if tick.ltp <= 0:
                self._stats["parse_errors"] += 1
                return None

            # Buffer and compute trade volume
            buf = self.get_buffer(symbol)

            # Out-of-order detection
            if buf.latest and tick.timestamp < buf.latest.timestamp:
                self._stats["out_of_order"] += 1

            trade_vol = buf.add(tick)

            # Dispatch to callbacks
            for cb in self._callbacks:
                try:
                    cb(tick, trade_vol)
                except Exception as exc:
                    logger.error("Tick callback error: %s", exc)

            return tick

        except Exception as exc:
            self._stats["parse_errors"] += 1
            logger.error("Tick parse error: %s — msg: %s", exc, str(msg)[:200])
            return None

    @property
    def stats(self) -> dict:
        return {
            **self._stats,
            "symbols": len(self._buffers),
            "buffer_sizes": {s: b.count for s, b in self._buffers.items()},
        }

    @property
    def symbols(self) -> list[str]:
        return list(self._buffers.keys())
