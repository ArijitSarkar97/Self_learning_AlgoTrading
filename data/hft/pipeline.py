"""
HFT Pipeline Orchestrator.

Wires together all components:
    MarketStream → TickProcessor → OrderBook → OrderFlow → FeatureEngine → SignalEngine
                                                                          → TickStorage

Usage:
    python -m data.hft.pipeline              # Start live pipeline
    python -m data.hft.pipeline --replay     # Replay historical data
    python -m data.hft.pipeline --stats      # Show system stats
"""

from __future__ import annotations

import time
from typing import Optional

from config.logging_config import get_logger, setup_logging
from data.hft import hft_config
from data.hft.tick_processor import TickProcessor, Tick
from data.hft.order_book import OrderBookEngine
from data.hft.order_flow import OrderFlowEngine
from data.hft.microstructure_features import FeatureEngine
from data.hft.hft_signals import HFTSignalEngine
from data.hft.tick_storage import TickStorage

logger = get_logger(__name__)


class HFTPipeline:
    """
    Central pipeline orchestrator.

    Connects all HFT components and manages the data flow:
    1. MarketStream delivers raw WebSocket messages
    2. TickProcessor parses into Tick objects
    3. OrderBookEngine updates bid/ask levels
    4. OrderFlowEngine classifies trades and tracks volume delta
    5. FeatureEngine computes microstructure features
    6. SignalEngine generates trading signals
    7. TickStorage persists tick data to Parquet
    """

    def __init__(self):
        cfg = hft_config.load_config()
        buf_cfg = cfg.get("tick_buffer", {})

        # Core components
        self.tick_processor = TickProcessor(max_buffer=buf_cfg.get("max_size", 50000))
        self.order_book = OrderBookEngine()
        self.order_flow = OrderFlowEngine()
        self.feature_engine = FeatureEngine()
        self.signal_engine = HFTSignalEngine()
        self.tick_storage = TickStorage()

        # Wire the pipeline
        self.tick_processor.register_callback(self._on_tick)

        # Signal engine receives features
        self.feature_engine.register_callback(self.signal_engine.on_features)

        self._market_stream = None
        self._running = False

    def _on_tick(self, tick: Tick, trade_vol: int) -> None:
        """
        Central tick handler — routes through the full pipeline.
        Called by TickProcessor for each parsed tick.
        """
        # 1. Update order book
        snapshot = self.order_book.on_tick(tick, trade_vol)

        # 2. Update order flow
        flow = self.order_flow.on_tick(tick, trade_vol)

        # 3. Compute features (uses latest snapshot + flow)
        ob_snap = snapshot or self.order_book.get_snapshot(tick.symbol)
        self.feature_engine.update(
            symbol=tick.symbol,
            snapshot=ob_snap,
            flow=flow,
            tick=tick,
        )

        # 4. Persist tick
        self.tick_storage.on_tick(tick, trade_vol)

    def _on_depth(self, depth_msg: dict) -> None:
        """Handle depth updates from TBT socket."""
        snapshot = self.order_book.on_depth(depth_msg)
        if snapshot:
            symbol = depth_msg.get("symbol", "")
            flow = self.order_flow.get_metrics(symbol)
            self.feature_engine.update(
                symbol=symbol,
                snapshot=snapshot,
                flow=flow,
            )

    def start_live(self) -> None:
        """Start live market data pipeline."""
        from data.hft.market_stream import MarketStream

        self._market_stream = MarketStream(
            on_tick=lambda msg: self.tick_processor.process_message(msg),
            on_depth=self._on_depth,
        )

        self.tick_storage.start_auto_flush()
        self._market_stream.start()
        self._running = True

        logger.info("HFT Pipeline started (live mode)")

    def start_replay(
        self,
        symbol: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        speed: float = 0.0,
    ) -> dict:
        """Start historical tick replay through the pipeline."""
        from data.hft.tick_replay import TickReplay

        replay = TickReplay()
        replay.register_callback(
            lambda msg: self.tick_processor.process_message(msg)
        )

        count = replay.load(symbol=symbol, start_date=start_date, end_date=end_date)
        if count == 0:
            logger.warning("No ticks to replay")
            return {"error": "no ticks found"}

        logger.info("Starting replay: %d ticks", count)
        stats = replay.run(speed=speed)

        # Get pipeline stats
        stats["pipeline"] = self.stats
        return stats

    def stop(self) -> None:
        """Stop all pipeline components."""
        self._running = False

        if self._market_stream:
            self._market_stream.stop()

        self.tick_storage.stop()
        logger.info("HFT Pipeline stopped")

    @property
    def stats(self) -> dict:
        return {
            "tick_processor": self.tick_processor.stats,
            "order_book": self.order_book.stats,
            "order_flow": self.order_flow.stats,
            "features": self.feature_engine.stats,
            "signals": self.signal_engine.stats,
            "storage": self.tick_storage.stats,
        }

    def print_stats(self) -> None:
        """Print formatted pipeline statistics."""
        s = self.stats
        print("\n" + "=" * 70)
        print("HFT PIPELINE STATUS")
        print("=" * 70)

        tp = s["tick_processor"]
        print(f"\nTick Processor:")
        print(f"  Total ticks:    {tp['total_ticks']:,}")
        print(f"  Parse errors:   {tp['parse_errors']:,}")
        print(f"  Out-of-order:   {tp['out_of_order']:,}")
        print(f"  Symbols:        {tp['symbols']}")

        ob = s["order_book"]
        print(f"\nOrder Book:")
        print(f"  Symbols:        {ob['symbols']}")

        of = s["order_flow"]
        print(f"\nOrder Flow:")
        print(f"  Symbols:        {of['symbols']}")

        sig = s["signals"]
        print(f"\nSignals:")
        print(f"  Total signals:  {sig['total_signals']:,}")
        print(f"  Rules:          {sig['rules']}")

        st = s["storage"]
        print(f"\nStorage:")
        print(f"  Written:        {st['total_written']:,}")
        print(f"  Buffered:       {st['buffered_ticks']:,}")
        print(f"  Flushes:        {st['flush_count']:,}")

        print("=" * 70)


# ── CLI ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    setup_logging("INFO")

    parser = argparse.ArgumentParser(description="HFT Pipeline")
    parser.add_argument("--live", action="store_true", help="Start live market stream")
    parser.add_argument("--replay", action="store_true", help="Replay historical ticks")
    parser.add_argument("--symbol", type=str, default=None, help="Symbol to replay")
    parser.add_argument("--start", type=str, default=None, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", type=str, default=None, help="End date YYYY-MM-DD")
    parser.add_argument("--speed", type=float, default=0.0, help="Replay speed (0=max)")
    parser.add_argument("--stats", action="store_true", help="Show pipeline stats")
    args = parser.parse_args()

    pipeline = HFTPipeline()

    if args.live:
        try:
            pipeline.start_live()
            print("Pipeline running. Press Ctrl+C to stop.")
            while True:
                time.sleep(30)
                pipeline.print_stats()
        except KeyboardInterrupt:
            pipeline.stop()

    elif args.replay:
        result = pipeline.start_replay(
            symbol=args.symbol,
            start_date=args.start,
            end_date=args.end,
            speed=args.speed,
        )
        pipeline.print_stats()

    elif args.stats:
        pipeline.print_stats()

    else:
        parser.print_help()
