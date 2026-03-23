"""
Real-time order book maintenance engine.

Maintains per-symbol bid/ask level books from WebSocket depth updates.
Supports snapshots for time-series analysis and imbalance computation.

Pipeline position: Tick Processor → **Order Book** → Feature Engine
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from config.logging_config import get_logger
from data.hft import hft_config

logger = get_logger(__name__)


@dataclass(slots=True)
class Level:
    """Single price level in the order book."""
    price: float
    quantity: int
    orders: int = 0      # Number of orders at this level (if available)
    timestamp: float = 0.0


@dataclass(slots=True)
class OrderBookSnapshot:
    """Point-in-time snapshot of the order book."""
    symbol: str
    timestamp: float
    bids: list[Level]     # Best bid first (descending price)
    asks: list[Level]     # Best ask first (ascending price)
    recv_time: float = 0.0

    @property
    def best_bid(self) -> Optional[Level]:
        return self.bids[0] if self.bids else None

    @property
    def best_ask(self) -> Optional[Level]:
        return self.asks[0] if self.asks else None

    @property
    def mid_price(self) -> float:
        if self.bids and self.asks:
            return (self.bids[0].price + self.asks[0].price) / 2
        return 0.0

    @property
    def spread(self) -> float:
        if self.bids and self.asks:
            return self.asks[0].price - self.bids[0].price
        return 0.0

    @property
    def spread_bps(self) -> float:
        mid = self.mid_price
        if mid > 0:
            return (self.spread / mid) * 10000
        return 0.0

    @property
    def bid_depth(self) -> int:
        """Total bid quantity across all levels."""
        return sum(l.quantity for l in self.bids)

    @property
    def ask_depth(self) -> int:
        """Total ask quantity across all levels."""
        return sum(l.quantity for l in self.asks)

    @property
    def imbalance(self) -> float:
        """
        Order book imbalance: (bid_depth - ask_depth) / (bid_depth + ask_depth).
        Positive = bid-heavy (buying pressure), Negative = ask-heavy (selling pressure).
        Range: [-1, 1]
        """
        total = self.bid_depth + self.ask_depth
        if total == 0:
            return 0.0
        return (self.bid_depth - self.ask_depth) / total

    @property
    def weighted_mid(self) -> float:
        """Volume-weighted mid price (micro-price)."""
        if not self.bids or not self.asks:
            return self.mid_price
        bb, ba = self.bids[0], self.asks[0]
        total_qty = bb.quantity + ba.quantity
        if total_qty == 0:
            return self.mid_price
        return (bb.price * ba.quantity + ba.price * bb.quantity) / total_qty

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "timestamp": self.timestamp,
            "mid_price": self.mid_price,
            "spread": self.spread,
            "spread_bps": self.spread_bps,
            "imbalance": self.imbalance,
            "weighted_mid": self.weighted_mid,
            "bid_depth": self.bid_depth,
            "ask_depth": self.ask_depth,
            "best_bid": self.bids[0].price if self.bids else 0,
            "best_ask": self.asks[0].price if self.asks else 0,
            "best_bid_qty": self.bids[0].quantity if self.bids else 0,
            "best_ask_qty": self.asks[0].quantity if self.asks else 0,
            "levels": len(self.bids),
        }


class SymbolOrderBook:
    """
    Per-symbol order book with level management and snapshot history.

    Maintains sorted bid/ask levels and periodic snapshots for
    time-series microstructure analysis.
    """

    __slots__ = (
        "symbol", "_levels", "_bids", "_asks",
        "_snapshots", "_max_snapshots", "_snapshot_interval_ms",
        "_last_snapshot_time", "_update_count",
    )

    def __init__(self, symbol: str, levels: int = 5, max_snapshots: int = 10000,
                 snapshot_interval_ms: int = 100):
        self.symbol = symbol
        self._levels = levels
        self._bids: list[Level] = []
        self._asks: list[Level] = []
        self._snapshots: deque[OrderBookSnapshot] = deque(maxlen=max_snapshots)
        self._max_snapshots = max_snapshots
        self._snapshot_interval_ms = snapshot_interval_ms
        self._last_snapshot_time = 0.0
        self._update_count = 0

    def update_from_tick(self, tick) -> Optional[OrderBookSnapshot]:
        """
        Update book from a Tick object (top-of-book only: bid/ask/bid_qty/ask_qty).
        Returns snapshot if interval elapsed.
        """
        now = time.time()
        self._update_count += 1

        if tick.bid > 0:
            self._bids = [Level(price=tick.bid, quantity=tick.bid_qty, timestamp=now)]
        if tick.ask > 0:
            self._asks = [Level(price=tick.ask, quantity=tick.ask_qty, timestamp=now)]

        return self._maybe_snapshot(now)

    def update_from_depth(self, depth_msg: dict) -> Optional[OrderBookSnapshot]:
        """
        Update book from a Fyers depth message.

        Expected format:
            {
                "symbol": "NSE:RELIANCE-EQ",
                "bids": [{"price": 2450.0, "quantity": 500, "orders": 10}, ...],
                "asks": [{"price": 2450.5, "quantity": 300, "orders": 8}, ...],
                "exch_feed_time": 1679900000
            }
        """
        now = time.time()
        self._update_count += 1

        raw_bids = depth_msg.get("bids", [])
        raw_asks = depth_msg.get("asks", [])
        ts = depth_msg.get("exch_feed_time", now)

        self._bids = [
            Level(
                price=float(b.get("price", 0)),
                quantity=int(b.get("quantity", b.get("volume", 0))),
                orders=int(b.get("orders", b.get("ord", 0))),
                timestamp=ts,
            )
            for b in raw_bids[:self._levels]
            if b.get("price", 0) > 0
        ]

        self._asks = [
            Level(
                price=float(a.get("price", 0)),
                quantity=int(a.get("quantity", a.get("volume", 0))),
                orders=int(a.get("orders", a.get("ord", 0))),
                timestamp=ts,
            )
            for a in raw_asks[:self._levels]
            if a.get("price", 0) > 0
        ]

        # Ensure sort: bids descending, asks ascending
        self._bids.sort(key=lambda l: l.price, reverse=True)
        self._asks.sort(key=lambda l: l.price)

        return self._maybe_snapshot(now)

    def _maybe_snapshot(self, now: float) -> Optional[OrderBookSnapshot]:
        """Take a snapshot if enough time has elapsed."""
        elapsed_ms = (now - self._last_snapshot_time) * 1000
        if elapsed_ms < self._snapshot_interval_ms:
            return None

        if not self._bids and not self._asks:
            return None

        snap = OrderBookSnapshot(
            symbol=self.symbol,
            timestamp=now,
            bids=list(self._bids),
            asks=list(self._asks),
            recv_time=now,
        )
        self._snapshots.append(snap)
        self._last_snapshot_time = now
        return snap

    @property
    def latest(self) -> Optional[OrderBookSnapshot]:
        return self._snapshots[-1] if self._snapshots else None

    @property
    def snapshot_count(self) -> int:
        return len(self._snapshots)

    def get_snapshots_since(self, timestamp: float) -> list[OrderBookSnapshot]:
        result = []
        for snap in reversed(self._snapshots):
            if snap.timestamp < timestamp:
                break
            result.append(snap)
        result.reverse()
        return result

    def get_last_n_snapshots(self, n: int) -> list[OrderBookSnapshot]:
        snaps = self._snapshots
        start = max(0, len(snaps) - n)
        return list(snaps)[start:]

    @property
    def current_bids(self) -> list[Level]:
        return list(self._bids)

    @property
    def current_asks(self) -> list[Level]:
        return list(self._asks)

    @property
    def stats(self) -> dict:
        return {
            "symbol": self.symbol,
            "updates": self._update_count,
            "snapshots": len(self._snapshots),
            "bid_levels": len(self._bids),
            "ask_levels": len(self._asks),
        }


class OrderBookEngine:
    """
    Central order book engine — manages per-symbol books.

    Routes tick and depth updates to the correct SymbolOrderBook,
    collects snapshots, and provides aggregated views.
    """

    def __init__(self):
        cfg = hft_config.load_config()
        ob_cfg = cfg.get("order_book", {})

        self._levels = ob_cfg.get("levels", 5)
        self._snapshot_interval_ms = ob_cfg.get("snapshot_interval_ms", 100)
        self._max_snapshots = ob_cfg.get("max_snapshots", 10000)

        self._books: dict[str, SymbolOrderBook] = {}
        self._snapshot_callbacks: list = []

    def get_book(self, symbol: str) -> SymbolOrderBook:
        if symbol not in self._books:
            self._books[symbol] = SymbolOrderBook(
                symbol=symbol,
                levels=self._levels,
                max_snapshots=self._max_snapshots,
                snapshot_interval_ms=self._snapshot_interval_ms,
            )
        return self._books[symbol]

    def on_tick(self, tick, trade_vol: int) -> Optional[OrderBookSnapshot]:
        """Process a tick update — called by TickProcessor callback."""
        book = self.get_book(tick.symbol)
        snap = book.update_from_tick(tick)

        if snap:
            for cb in self._snapshot_callbacks:
                try:
                    cb(snap)
                except Exception as exc:
                    logger.error("Snapshot callback error: %s", exc)

        return snap

    def on_depth(self, depth_msg: dict) -> Optional[OrderBookSnapshot]:
        """Process a depth update from TBT socket."""
        symbol = depth_msg.get("symbol", "")
        if not symbol:
            return None

        book = self.get_book(symbol)
        snap = book.update_from_depth(depth_msg)

        if snap:
            for cb in self._snapshot_callbacks:
                try:
                    cb(snap)
                except Exception as exc:
                    logger.error("Snapshot callback error: %s", exc)

        return snap

    def register_snapshot_callback(self, fn) -> None:
        self._snapshot_callbacks.append(fn)

    def get_snapshot(self, symbol: str) -> Optional[OrderBookSnapshot]:
        book = self._books.get(symbol)
        return book.latest if book else None

    @property
    def stats(self) -> dict:
        return {
            "symbols": len(self._books),
            "books": {s: b.stats for s, b in self._books.items()},
        }
