"""
Delta Exchange WebSocket client — auto-reconnect, heartbeat, channel routing.

Connects to wss://socket.india.delta.exchange and subscribes to:
  v2/ticker, all_trades, l2_orderbook, candlestick_1m
"""

from __future__ import annotations
import asyncio
import json
import logging
import time
from typing import Callable, Awaitable

import websockets
from websockets.exceptions import ConnectionClosed, InvalidStatusCode

from .config import WSConfig

logger = logging.getLogger("delta.stream")

# Type alias for message handlers
MsgHandler = Callable[[dict], Awaitable[None]]


class DeltaMarketStream:
    """Async WebSocket client for Delta Exchange real-time data."""

    CHANNELS = ["v2/ticker", "all_trades", "l2_orderbook", "candlestick_1m"]

    def __init__(self, cfg: WSConfig, symbols: list[str]):
        self._cfg = cfg
        self._symbols = symbols
        self._ws = None
        self._running = False
        self._handlers: dict[str, list[MsgHandler]] = {}
        self._reconnect_count = 0
        self._last_msg_time = 0.0

    # ── Public API ──────────────────────────────────────────────────────

    def on(self, channel: str, handler: MsgHandler):
        """Register a handler for a specific channel type."""
        self._handlers.setdefault(channel, []).append(handler)

    async def start(self):
        """Connect and begin processing messages. Blocks until stop() is called."""
        self._running = True
        while self._running and self._reconnect_count < self._cfg.max_reconnect_attempts:
            try:
                await self._connect_and_listen()
            except (ConnectionClosed, ConnectionError, OSError, InvalidStatusCode) as e:
                if not self._running:
                    break
                self._reconnect_count += 1
                delay = min(self._cfg.reconnect_delay * self._reconnect_count, 60)
                logger.warning(
                    "Connection lost (%s). Reconnecting in %ds (attempt %d/%d)",
                    e, delay, self._reconnect_count, self._cfg.max_reconnect_attempts,
                )
                await asyncio.sleep(delay)
            except Exception:
                logger.exception("Unexpected WebSocket error")
                if not self._running:
                    break
                await asyncio.sleep(self._cfg.reconnect_delay)

        if self._reconnect_count >= self._cfg.max_reconnect_attempts:
            logger.error("Max reconnect attempts reached. Giving up.")

    async def stop(self):
        """Gracefully shut down the stream."""
        self._running = False
        if self._ws:
            await self._ws.close()
            logger.info("WebSocket closed")

    @property
    def is_connected(self) -> bool:
        if self._ws is None:
            return False
        # websockets v16+: use .state; older: use .open
        try:
            from websockets.protocol import State
            return self._ws.state is State.OPEN
        except (ImportError, AttributeError):
            try:
                return self._ws.open
            except AttributeError:
                return False

    @property
    def last_message_age(self) -> float:
        return time.time() - self._last_msg_time if self._last_msg_time else float("inf")

    # ── Internal ────────────────────────────────────────────────────────

    async def _connect_and_listen(self):
        """Single connection lifecycle: connect → subscribe → read loop."""
        logger.info("Connecting to %s ...", self._cfg.url)

        async with websockets.connect(
            self._cfg.url,
            ping_interval=self._cfg.heartbeat_interval,
            ping_timeout=10,
            close_timeout=5,
            max_size=2**22,  # 4 MB
        ) as ws:
            self._ws = ws
            self._reconnect_count = 0
            logger.info("Connected to Delta Exchange")

            await self._subscribe(ws)
            heartbeat_task = asyncio.create_task(self._heartbeat_loop(ws))

            try:
                async for raw in ws:
                    self._last_msg_time = time.time()
                    try:
                        msg = json.loads(raw)
                        await self._dispatch(msg)
                    except json.JSONDecodeError:
                        logger.debug("Non-JSON message: %s", raw[:200])
            finally:
                heartbeat_task.cancel()
                self._ws = None

    async def _subscribe(self, ws):
        """Subscribe to all channels for all symbols."""
        channels = [{"name": ch, "symbols": self._symbols} for ch in self.CHANNELS]
        payload = {"type": "subscribe", "payload": {"channels": channels}}
        await ws.send(json.dumps(payload))
        logger.info("Subscribed to %s for %s", self.CHANNELS, self._symbols)

    async def _heartbeat_loop(self, ws):
        """Send periodic heartbeats to keep the connection alive."""
        while True:
            await asyncio.sleep(self._cfg.heartbeat_interval)
            try:
                await ws.send(json.dumps({"type": "enable_heartbeat"}))
            except Exception:
                break

    async def _dispatch(self, msg: dict):
        """Route message to registered handlers by type."""
        msg_type = msg.get("type", "")

        # Subscription confirmations and heartbeats
        if msg_type in ("subscriptions", "heartbeat", "pong", "confirm_heartbeat"):
            return

        # Error messages
        if msg_type == "error":
            logger.error("Delta error: %s", msg)
            return

        # Dispatch to registered handlers
        handlers = self._handlers.get(msg_type, [])
        for handler in handlers:
            try:
                await handler(msg)
            except Exception:
                logger.exception("Handler error for %s", msg_type)

        # Also fire catch-all handlers
        for handler in self._handlers.get("*", []):
            try:
                await handler(msg)
            except Exception:
                logger.exception("Catch-all handler error")
