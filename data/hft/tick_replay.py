"""
Historical tick replay engine for backtesting HFT strategies.

Reads stored tick data (Parquet) and replays through the full pipeline
at configurable speed. Supports time-range filtering and speed control.

Usage:
    replay = TickReplay()
    replay.load("NSE:RELIANCE-EQ", "2026-03-20", "2026-03-21")
    replay.run(speed=1.0)    # 1.0 = real-time, 0 = max speed
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional

from config.logging_config import get_logger
from data.hft import hft_config

logger = get_logger(__name__)


class TickReplay:
    """
    Replays historical tick data through the HFT pipeline.

    Loads Parquet tick files and feeds them to registered callbacks
    at configurable replay speed.
    """

    def __init__(self):
        cfg = hft_config.load_config()
        storage_cfg = cfg.get("storage", {})
        self._tick_dir = Path(storage_cfg.get(
            "tick_parquet_dir", "D:/Self_learning/data/hft/tick_data"
        ))
        self._callbacks: list[Callable[[dict], None]] = []
        self._running = False
        self._paused = False

        # Replay state
        self._ticks: list[dict] = []
        self._current_index = 0
        self._total_ticks = 0
        self._replayed = 0

    def register_callback(self, fn: Callable[[dict], None]) -> None:
        """Register a callback that receives each replayed tick as a dict."""
        self._callbacks.append(fn)

    def load(
        self,
        symbol: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> int:
        """
        Load tick data from Parquet files.

        Args:
            symbol: Filter to specific symbol (None = all)
            start_date: Start date string "YYYY-MM-DD" (None = no filter)
            end_date: End date string "YYYY-MM-DD" (None = no filter)

        Returns:
            Number of ticks loaded.
        """
        try:
            import pyarrow.parquet as pq
            import pandas as pd
        except ImportError:
            raise ImportError("pyarrow and pandas required. Run: pip install pyarrow pandas")

        if not self._tick_dir.exists():
            logger.warning("Tick data directory does not exist: %s", self._tick_dir)
            return 0

        # Find matching Parquet files
        parquet_files = sorted(self._tick_dir.glob("*.parquet"))
        if symbol:
            safe_name = symbol.replace(":", "_").replace("-", "_")
            parquet_files = [f for f in parquet_files if safe_name in f.stem]

        if not parquet_files:
            logger.warning("No Parquet files found for symbol=%s", symbol)
            return 0

        all_ticks = []

        for pf in parquet_files:
            try:
                table = pq.read_table(pf)
                df = table.to_pandas()

                # Apply date filters
                if "timestamp" in df.columns:
                    if start_date:
                        start_ts = pd.Timestamp(start_date).timestamp()
                        df = df[df["timestamp"] >= start_ts]
                    if end_date:
                        end_ts = pd.Timestamp(end_date).timestamp() + 86400
                        df = df[df["timestamp"] < end_ts]

                # Filter by symbol column if present
                if symbol and "symbol" in df.columns:
                    df = df[df["symbol"] == symbol]

                records = df.to_dict("records")
                all_ticks.extend(records)
                logger.info("Loaded %d ticks from %s", len(records), pf.name)

            except Exception as exc:
                logger.error("Failed to read %s: %s", pf, exc)

        # Sort by timestamp
        all_ticks.sort(key=lambda t: t.get("timestamp", 0))

        self._ticks = all_ticks
        self._total_ticks = len(all_ticks)
        self._current_index = 0
        self._replayed = 0

        logger.info(
            "Loaded %d total ticks for replay (symbol=%s, %s to %s)",
            self._total_ticks, symbol or "ALL", start_date or "start", end_date or "end",
        )
        return self._total_ticks

    def load_from_dataframe(self, df) -> int:
        """Load ticks directly from a pandas DataFrame."""
        self._ticks = df.to_dict("records")
        self._ticks.sort(key=lambda t: t.get("timestamp", 0))
        self._total_ticks = len(self._ticks)
        self._current_index = 0
        self._replayed = 0
        return self._total_ticks

    def run(self, speed: float = 0.0, max_ticks: int = 0) -> dict:
        """
        Run the replay.

        Args:
            speed: Replay speed multiplier.
                   0.0 = max speed (no delays)
                   1.0 = real-time
                   2.0 = 2x speed
            max_ticks: Stop after N ticks (0 = all)

        Returns:
            Replay statistics dict.
        """
        if not self._ticks:
            logger.warning("No ticks loaded for replay")
            return {"error": "no ticks loaded"}

        self._running = True
        self._paused = False
        start_time = time.time()

        limit = max_ticks if max_ticks > 0 else self._total_ticks
        prev_ts = 0.0

        logger.info(
            "Starting replay: %d ticks, speed=%.1fx",
            min(limit, self._total_ticks - self._current_index), speed,
        )

        replayed = 0

        while self._running and self._current_index < self._total_ticks and replayed < limit:
            if self._paused:
                time.sleep(0.01)
                continue

            tick = self._ticks[self._current_index]
            self._current_index += 1
            replayed += 1
            self._replayed += 1

            # Speed control: sleep to match real-time intervals
            if speed > 0 and prev_ts > 0:
                tick_ts = tick.get("timestamp", 0)
                if tick_ts > prev_ts:
                    delay = (tick_ts - prev_ts) / speed
                    if delay > 0 and delay < 5.0:  # Cap max delay at 5s
                        time.sleep(delay)

            prev_ts = tick.get("timestamp", 0)

            # Dispatch to callbacks
            for cb in self._callbacks:
                try:
                    cb(tick)
                except Exception as exc:
                    logger.error("Replay callback error: %s", exc)

        elapsed = time.time() - start_time
        self._running = False

        stats = {
            "ticks_replayed": replayed,
            "elapsed_sec": round(elapsed, 3),
            "ticks_per_sec": round(replayed / max(elapsed, 0.001), 1),
            "total_available": self._total_ticks,
            "remaining": self._total_ticks - self._current_index,
        }

        logger.info(
            "Replay complete: %d ticks in %.2fs (%.0f ticks/sec)",
            replayed, elapsed, stats["ticks_per_sec"],
        )
        return stats

    def step(self, n: int = 1) -> list[dict]:
        """Advance replay by N ticks without delay. Returns the ticks."""
        ticks_out = []
        for _ in range(n):
            if self._current_index >= self._total_ticks:
                break

            tick = self._ticks[self._current_index]
            self._current_index += 1
            self._replayed += 1
            ticks_out.append(tick)

            for cb in self._callbacks:
                try:
                    cb(tick)
                except Exception as exc:
                    logger.error("Step callback error: %s", exc)

        return ticks_out

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def stop(self) -> None:
        self._running = False

    def reset(self) -> None:
        """Reset replay to the beginning."""
        self._current_index = 0
        self._replayed = 0

    def seek(self, timestamp: float) -> int:
        """Seek to the first tick at or after the given timestamp."""
        for i, tick in enumerate(self._ticks):
            if tick.get("timestamp", 0) >= timestamp:
                self._current_index = i
                return i
        return self._current_index

    @property
    def progress(self) -> float:
        if self._total_ticks == 0:
            return 0.0
        return self._current_index / self._total_ticks

    @property
    def stats(self) -> dict:
        return {
            "total_ticks": self._total_ticks,
            "replayed": self._replayed,
            "current_index": self._current_index,
            "progress_pct": round(self.progress * 100, 1),
            "running": self._running,
            "paused": self._paused,
        }
