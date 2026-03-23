"""
Delta Paper Trading System — main orchestrator.
Wires all components together and runs the async event loop.

Usage:
    python -m delta_paper_trading.main
    python run_delta.py
"""

from __future__ import annotations
import asyncio
import logging
import signal
import sys
import time
from pathlib import Path

from .config import load_settings, Settings
from .market_stream import DeltaMarketStream
from .tick_processor import TickProcessor
from .candle_engine import CandleEngine
from .order_book import OrderBookEngine
from .feature_engine import FeatureEngine
from .strategy_engine import StrategyEngine
from .risk_manager import RiskManager
from .paper_trader import PaperTrader
from .data_storage import DataStorage
from .models import SignalType

logger = logging.getLogger("delta.main")


class DeltaTradingSystem:
    """
    Top-level orchestrator — connects all components and manages the event loop.
    """

    def __init__(self, settings: Settings | None = None, base_dir: str = "."):
        self.cfg = settings or load_settings()
        self._base_dir = base_dir
        self._running = False

        # ── Wire components ──
        self.stream = DeltaMarketStream(self.cfg.ws, self.cfg.symbols)
        self.ticks = TickProcessor()
        self.candles = CandleEngine(self.cfg.timeframes)
        self.orderbook = OrderBookEngine()
        self.features = FeatureEngine(self.cfg.strategy)
        self.strategy = StrategyEngine(self.cfg.strategy)
        self.risk = RiskManager(self.cfg.risk)
        self.trader = PaperTrader(self.risk)
        self.storage = DataStorage(self.cfg.storage, base_dir)

        # ── Connect callbacks ──
        # Ticks feed into candle engine
        self.ticks.on_tick(self.candles.process_tick)

        # Candle completion triggers feature → strategy → trade pipeline
        self.candles.on_candle_complete(self._on_candle_complete)

        # Trade close events trigger logging
        self.trader.on_trade_event(self._on_trade_event)

        # Register WebSocket handlers
        self.stream.on("all_trades", self.ticks.handle_trades)
        self.stream.on("l2_orderbook", self.orderbook.handle_orderbook)
        self.stream.on("candlestick_1m", self.candles.handle_candlestick)
        self.stream.on("v2/ticker", self._on_ticker)

        # Latest prices for position updates
        self._prices: dict[str, float] = {}

    # ── Lifecycle ───────────────────────────────────────────────────────

    async def start(self):
        """Start the trading system."""
        self._running = True
        logger.info("=" * 60)
        logger.info("Delta Paper Trading System starting")
        logger.info("Symbols: %s | Timeframes: %s", self.cfg.symbols, self.cfg.timeframes)
        logger.info("Capital: $%.2f | Risk/trade: %.1f%%", self.cfg.risk.capital, self.cfg.risk.risk_per_trade_pct)
        logger.info("=" * 60)

        # Load previous state if any
        state = self.storage.load_state()
        if state:
            self.trader.load_state(state)
            logger.info("Restored previous state")

        # Start concurrent tasks
        tasks = [
            asyncio.create_task(self.stream.start(), name="ws-stream"),
            asyncio.create_task(self._price_update_loop(), name="price-updater"),
            asyncio.create_task(self._status_loop(), name="status-printer"),
            asyncio.create_task(self._save_loop(), name="data-saver"),
        ]

        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            logger.info("Tasks cancelled, shutting down")
        finally:
            await self.stop()

    async def stop(self):
        """Gracefully shut down."""
        self._running = False
        await self.stream.stop()

        # Save final state
        self._save_data()
        logger.info("System stopped. Final state saved.")

    # ── Event Handlers ──────────────────────────────────────────────────

    async def _on_ticker(self, msg: dict):
        """Handle v2/ticker messages — extract latest price."""
        symbol = msg.get("symbol", "")
        price = None

        # Try various price fields
        for field in ("mark_price", "spot_price", "last_price", "close"):
            val = msg.get(field)
            if val:
                try:
                    p = float(val)
                    if p > 0:
                        price = p
                        break
                except (ValueError, TypeError):
                    continue

        if symbol and price:
            self._prices[symbol] = price

    def _on_candle_complete(self, symbol: str, timeframe: int, candle):
        """
        Pipeline: candle close → compute features → evaluate strategy → execute trade.
        Only trigger on the primary timeframe (1m) to avoid duplicate signals.
        """
        if timeframe != self.cfg.timeframes[0]:
            return

        # Get candle history for feature computation
        candle_history = self.candles.get_candles(symbol, timeframe)
        if len(candle_history) < self.cfg.strategy.ema_slow + 1:
            return

        # Compute features
        ob = self.orderbook.get_book(symbol)
        velocity = self.ticks.get_trade_velocity(symbol)
        feat = self.features.compute(symbol, candle_history, ob, velocity)
        if not feat:
            return

        # Evaluate strategy
        sig = self.strategy.evaluate(feat)
        if sig.type == SignalType.FLAT:
            return

        # Execute trade
        self.trader.execute_signal(sig)

    def _on_trade_event(self, event_type: str, trade):
        """Log trade events to storage."""
        if event_type == "close":
            self.storage.log_trade(trade)

    # ── Background Loops ────────────────────────────────────────────────

    async def _price_update_loop(self):
        """Periodically update open trade prices and check SL/TP."""
        while self._running:
            await asyncio.sleep(1)
            if self._prices and self.trader.open_count > 0:
                self.trader.update_prices(self._prices)

    async def _status_loop(self):
        """Print system status periodically."""
        while self._running:
            await asyncio.sleep(30)
            self._print_status()

    async def _save_loop(self):
        """Periodically save data to disk."""
        while self._running:
            await asyncio.sleep(60)
            self._save_data()

    # ── Helpers ─────────────────────────────────────────────────────────

    def _print_status(self):
        snap = self.trader.get_snapshot()
        tick_stats = self.ticks.stats
        logger.info(
            "STATUS | Ticks: %d | Candles: %s | OB updates: %d | "
            "Open: %d | Closed: %d | PnL: $%.2f | WR: %.1f%% | Daily: $%.2f (%d trades)",
            tick_stats["total"],
            {s: len(self.candles.get_candles(s, self.cfg.timeframes[0])) for s in self.cfg.symbols},
            self.orderbook.update_count,
            snap.open_trades, snap.closed_trades,
            snap.realized_pnl + snap.unrealized_pnl,
            snap.win_rate * 100,
            snap.daily_pnl, snap.daily_trades,
        )
        # Price display
        for sym, price in self._prices.items():
            logger.info("  %s: $%.2f", sym, price)

    def _save_data(self):
        """Flush candles and state to disk."""
        for symbol in self.cfg.symbols:
            for tf in self.cfg.timeframes:
                candles = self.candles.get_candles(symbol, tf)
                if candles:
                    self.storage.save_candles(symbol, tf, candles)

        self.storage.save_state(self.trader.to_dict())

    @staticmethod
    def _jsonify(obj):
        """Recursively convert numpy/non-serializable types to JSON-safe Python types."""
        import numpy as np
        if isinstance(obj, dict):
            return {k: DeltaTradingSystem._jsonify(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [DeltaTradingSystem._jsonify(v) for v in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    def get_status(self) -> dict:
        """Get full system status as dict (used by API)."""
        snap = self.trader.get_snapshot()
        raw = {
            "running": self._running,
            "connected": self.stream.is_connected,
            "symbols": self.cfg.symbols,
            "prices": dict(self._prices),
            "tick_stats": self.ticks.stats,
            "orderbook_updates": self.orderbook.update_count,
            "signals_generated": self.strategy.signal_count,
            "portfolio": self.trader.to_dict(),
            "snapshot": {
                "capital": snap.capital,
                "available": snap.available,
                "unrealized_pnl": snap.unrealized_pnl,
                "realized_pnl": snap.realized_pnl,
                "open_trades": snap.open_trades,
                "closed_trades": snap.closed_trades,
                "win_rate": snap.win_rate,
                "sharpe": snap.sharpe,
                "max_drawdown_pct": snap.max_drawdown_pct,
                "daily_pnl": snap.daily_pnl,
                "daily_trades": snap.daily_trades,
            },
            "features": {
                sym: self.features.get_features(sym).to_dict()
                for sym in self.cfg.symbols
                if self.features.get_features(sym)
            },
            "last_signals": {
                sym: self.strategy.get_last_signal(sym).to_dict()
                for sym in self.cfg.symbols
                if self.strategy.get_last_signal(sym)
            },
            "orderbook_metrics": {
                sym: self.orderbook.get_metrics(sym)
                for sym in self.cfg.symbols
            },
        }
        return self._jsonify(raw)


# ── Setup Logging ───────────────────────────────────────────────────────

def setup_logging(level: str = "INFO", log_file: str | None = None):
    fmt = "%(asctime)s | %(name)-18s | %(levelname)-5s | %(message)s"
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(level=getattr(logging, level, logging.INFO), format=fmt, handlers=handlers)
    # Quiet noisy libraries
    logging.getLogger("websockets").setLevel(logging.WARNING)


# ── Entry Point ─────────────────────────────────────────────────────────

def run():
    """Standalone entry point."""
    cfg = load_settings()
    setup_logging(cfg.log_level, cfg.log_file)

    system = DeltaTradingSystem(cfg)

    # Handle Ctrl+C gracefully
    loop = asyncio.new_event_loop()

    def shutdown():
        logger.info("Shutdown signal received")
        loop.create_task(system.stop())

    for sig_name in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig_name, shutdown)
        except NotImplementedError:
            # Windows doesn't support add_signal_handler
            pass

    try:
        loop.run_until_complete(system.start())
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt")
        loop.run_until_complete(system.stop())
    finally:
        loop.close()


if __name__ == "__main__":
    run()
