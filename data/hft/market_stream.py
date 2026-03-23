"""
Fyers WebSocket real-time market data stream.

Connects to FyersDataSocket for price/depth updates and optionally
FyersTbtSocket for 50-level tick-by-tick depth (premium feature).

Usage:
    stream = MarketStream(on_tick=my_callback)
    stream.start()          # non-blocking
    stream.stop()           # graceful shutdown
"""

from __future__ import annotations

import os
import threading
import time
from typing import Callable, Optional

from config.logging_config import get_logger
from data.hft import hft_config

logger = get_logger(__name__)


class MarketStream:
    """
    Manages Fyers WebSocket connections for real-time tick data.

    Wraps FyersDataSocket (lite/full mode) and optionally FyersTbtSocket
    for 50-level depth data. Handles reconnection, symbol subscription,
    and dispatches raw messages to registered callbacks.
    """

    def __init__(
        self,
        on_tick: Optional[Callable[[dict], None]] = None,
        on_depth: Optional[Callable[[dict], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        access_token: Optional[str] = None,
    ):
        cfg = hft_config.load_config()
        self._stream_cfg = cfg.get("stream", {})

        self._symbols = hft_config.get_symbols()
        self._mode = self._stream_cfg.get("mode", "full")
        self._reconnect = self._stream_cfg.get("reconnect", True)
        self._reconnect_retries = self._stream_cfg.get("reconnect_retries", 10)
        self._enable_tbt = self._stream_cfg.get("enable_tbt", False)

        self._on_tick = on_tick
        self._on_depth = on_depth
        self._on_error = on_error

        self._access_token = access_token or os.getenv("FYERS_ACCESS_TOKEN", "")
        self._data_socket = None
        self._tbt_socket = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._stats = {
            "messages_received": 0,
            "reconnects": 0,
            "errors": 0,
            "last_message_time": 0.0,
        }

    # ── WebSocket callbacks ─────────────────────────────────────────────

    def _on_message(self, message: dict) -> None:
        """Handle incoming price/quote message from FyersDataSocket."""
        self._stats["messages_received"] += 1
        self._stats["last_message_time"] = time.time()

        if self._on_tick:
            try:
                self._on_tick(message)
            except Exception as exc:
                logger.error("Tick callback error: %s", exc)

    def _on_depth_message(self, message: dict) -> None:
        """Handle incoming depth message from FyersTbtSocket."""
        self._stats["messages_received"] += 1
        self._stats["last_message_time"] = time.time()

        if self._on_depth:
            try:
                self._on_depth(message)
            except Exception as exc:
                logger.error("Depth callback error: %s", exc)

    def _on_ws_error(self, error) -> None:
        """Handle WebSocket errors."""
        self._stats["errors"] += 1
        logger.error("WebSocket error: %s", error)
        if self._on_error:
            self._on_error(str(error))

    def _on_ws_close(self, *args) -> None:
        """Handle WebSocket close."""
        logger.warning("WebSocket connection closed")

    def _on_ws_open(self) -> None:
        """Handle WebSocket open — subscribe to symbols."""
        logger.info("WebSocket connected, subscribing to %d symbols", len(self._symbols))

    # ── Connection management ───────────────────────────────────────────

    def _connect_data_socket(self) -> None:
        """Initialize and connect FyersDataSocket."""
        try:
            from fyers_apiv3.FyersWebsocket import data_ws
        except ImportError:
            raise ImportError(
                "fyers-apiv3 not installed. Run: pip install fyers-apiv3"
            )

        if not self._access_token:
            raise RuntimeError(
                "No Fyers access token. Authenticate first via:\n"
                "  python -m cli.main fyers login"
            )

        client_id = os.getenv("FYERS_CLIENT_ID", "")

        self._data_socket = data_ws.FyersDataSocket(
            access_token=f"{client_id}:{self._access_token}",
            log_path="",
            litemode=self._mode == "lite",
            write_to_file=False,
            reconnect=self._reconnect,
            on_connect=self._on_ws_open,
            on_close=self._on_ws_close,
            on_error=self._on_ws_error,
            on_message=self._on_message,
        )

        # Subscribe to symbols
        self._data_socket.subscribe(symbols=self._symbols)
        self._data_socket.keep_running()

    def _connect_tbt_socket(self) -> None:
        """Initialize and connect FyersTbtSocket for 50-level depth."""
        try:
            from fyers_apiv3.FyersWebsocket import data_ws
        except ImportError:
            raise ImportError("fyers-apiv3 not installed.")

        client_id = os.getenv("FYERS_CLIENT_ID", "")

        self._tbt_socket = data_ws.FyersTbtSocket(
            access_token=f"{client_id}:{self._access_token}",
            log_path="",
            write_to_file=False,
            reconnect=self._reconnect,
            on_connect=lambda: logger.info("TBT socket connected"),
            on_close=lambda *a: logger.warning("TBT socket closed"),
            on_error=self._on_ws_error,
            on_message=self._on_depth_message,
        )

        self._tbt_socket.subscribe(symbols=self._symbols)
        self._tbt_socket.keep_running()

    def _run(self) -> None:
        """Main stream loop — runs in background thread."""
        retry = 0
        while self._running and retry < self._reconnect_retries:
            try:
                logger.info(
                    "Starting market stream (mode=%s, symbols=%d, tbt=%s)",
                    self._mode, len(self._symbols), self._enable_tbt,
                )
                self._connect_data_socket()

                if self._enable_tbt:
                    self._connect_tbt_socket()

                # keep_running() blocks, so if we reach here it means disconnected
                retry = 0  # reset on successful connection

            except Exception as exc:
                retry += 1
                self._stats["reconnects"] += 1
                wait = min(2 ** retry, 60)
                logger.error(
                    "Stream error (attempt %d/%d): %s — retrying in %ds",
                    retry, self._reconnect_retries, exc, wait,
                )
                time.sleep(wait)

        if retry >= self._reconnect_retries:
            logger.error("Max reconnect retries reached. Stream stopped.")
            self._running = False

    # ── Public API ──────────────────────────────────────────────────────

    def start(self) -> None:
        """Start streaming in a background daemon thread."""
        if self._running:
            logger.warning("Stream already running")
            return

        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="market-stream")
        self._thread.start()
        logger.info("Market stream thread started")

    def stop(self) -> None:
        """Stop streaming gracefully."""
        self._running = False

        if self._data_socket:
            try:
                self._data_socket.unsubscribe(symbols=self._symbols)
            except Exception:
                pass

        if self._tbt_socket:
            try:
                self._tbt_socket.unsubscribe(symbols=self._symbols)
            except Exception:
                pass

        logger.info("Market stream stopped")

    def update_symbols(self, symbols: list[str]) -> None:
        """Update symbol subscription at runtime."""
        old = set(self._symbols)
        new = set(symbols)

        to_unsub = list(old - new)
        to_sub = list(new - old)

        if self._data_socket:
            if to_unsub:
                self._data_socket.unsubscribe(symbols=to_unsub)
            if to_sub:
                self._data_socket.subscribe(symbols=to_sub)

        self._symbols = symbols
        logger.info("Symbols updated: +%d -%d (total %d)", len(to_sub), len(to_unsub), len(symbols))

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def stats(self) -> dict:
        return {
            **self._stats,
            "running": self._running,
            "symbols": len(self._symbols),
            "mode": self._mode,
            "tbt_enabled": self._enable_tbt,
        }
