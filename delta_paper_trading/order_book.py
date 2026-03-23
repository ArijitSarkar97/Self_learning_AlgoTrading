"""
Order Book Engine — maintains Level 2 book from Delta WebSocket snapshots.
Computes spread, imbalance, depth ratio, and liquidity metrics.
"""

from __future__ import annotations
import logging
import time

from .models import OrderBook, OrderBookLevel

logger = logging.getLogger("delta.orderbook")


class OrderBookEngine:
    """Maintain real-time order books per symbol."""

    def __init__(self, depth: int = 10):
        self._depth = depth
        self._books: dict[str, OrderBook] = {}
        self._update_count = 0

    def get_book(self, symbol: str) -> OrderBook | None:
        return self._books.get(symbol)

    @property
    def symbols(self) -> list[str]:
        return list(self._books.keys())

    @property
    def update_count(self) -> int:
        return self._update_count

    async def handle_orderbook(self, msg: dict):
        """
        Handle l2_orderbook messages from Delta.
        Format:
        {
          "type": "l2_orderbook",
          "symbol": "BTCUSD",
          "buy": [{"limit_price": "68000", "size": 100}, ...],
          "sell": [{"limit_price": "68001", "size": 50}, ...]
        }
        Or array format: "buy": [[price, size], ...]
        """
        symbol = msg.get("symbol", "")
        if not symbol:
            return

        try:
            bids = self._parse_levels(msg.get("buy", []))
            asks = self._parse_levels(msg.get("sell", []))

            # Sort: bids descending, asks ascending
            bids.sort(key=lambda l: l.price, reverse=True)
            asks.sort(key=lambda l: l.price)

            # Trim to depth
            bids = bids[:self._depth]
            asks = asks[:self._depth]

            self._books[symbol] = OrderBook(
                symbol=symbol,
                bids=bids,
                asks=asks,
                timestamp=time.time(),
            )
            self._update_count += 1

        except Exception:
            logger.debug("Failed to parse orderbook for %s", symbol, exc_info=True)

    def _parse_levels(self, raw_levels: list) -> list[OrderBookLevel]:
        """Parse order book levels from either dict or array format."""
        levels = []
        for level in raw_levels:
            try:
                if isinstance(level, dict):
                    price = float(level.get("limit_price") or level.get("price", 0))
                    size = float(level.get("size") or level.get("quantity", 0))
                elif isinstance(level, (list, tuple)) and len(level) >= 2:
                    price = float(level[0])
                    size = float(level[1])
                else:
                    continue

                if price > 0 and size > 0:
                    levels.append(OrderBookLevel(price=price, size=size))
            except (ValueError, TypeError, IndexError):
                continue
        return levels

    def get_metrics(self, symbol: str) -> dict:
        """Get computed order book metrics for a symbol."""
        book = self._books.get(symbol)
        if not book or not book.bids or not book.asks:
            return {
                "spread_bps": 0, "imbalance": 0, "depth_ratio": 1,
                "bid_depth": 0, "ask_depth": 0, "mid_price": 0,
            }
        return {
            "spread_bps": round(book.spread_bps, 2),
            "imbalance": round(book.imbalance, 4),
            "depth_ratio": round(book.depth_ratio, 4),
            "bid_depth": round(book.bid_depth, 4),
            "ask_depth": round(book.ask_depth, 4),
            "mid_price": round(book.mid_price, 2),
            "best_bid": round(book.best_bid, 2),
            "best_ask": round(book.best_ask, 2),
        }
