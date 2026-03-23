"""
Batched Parquet tick writer.

Accumulates ticks in memory and flushes to Parquet files periodically.
One file per symbol per day for efficient historical access.

Thread-safe via lock on flush operations.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

from config.logging_config import get_logger
from data.hft import hft_config
from data.hft.tick_processor import Tick

logger = get_logger(__name__)


class TickStorage:
    """
    Batched tick-to-Parquet writer.

    Accumulates ticks in per-symbol buffers and flushes to Parquet
    files at configured intervals or when batch size is reached.
    """

    def __init__(self):
        cfg = hft_config.load_config()
        buf_cfg = cfg.get("tick_buffer", {})
        storage_cfg = cfg.get("storage", {})

        self._flush_interval = buf_cfg.get("flush_interval_sec", 30)
        self._batch_size = buf_cfg.get("batch_size", 1000)
        self._tick_dir = Path(storage_cfg.get(
            "tick_parquet_dir", "D:/Self_learning/data/hft/tick_data"
        ))
        self._tick_dir.mkdir(parents=True, exist_ok=True)

        self._buffers: dict[str, list[dict]] = defaultdict(list)
        self._lock = threading.Lock()
        self._last_flush = time.time()
        self._total_written = 0
        self._flush_count = 0

        # Auto-flush timer
        self._timer: Optional[threading.Timer] = None
        self._running = False

    def on_tick(self, tick: Tick, trade_vol: int) -> None:
        """TickProcessor callback — accumulates tick data."""
        record = {
            "symbol": tick.symbol,
            "timestamp": tick.timestamp,
            "ltp": tick.ltp,
            "volume": tick.volume,
            "open": tick.open,
            "high": tick.high,
            "low": tick.low,
            "close": tick.close,
            "bid": tick.bid,
            "ask": tick.ask,
            "bid_qty": tick.bid_qty,
            "ask_qty": tick.ask_qty,
            "last_qty": tick.last_qty,
            "change_pct": tick.change_pct,
            "recv_time": tick.recv_time,
            "trade_vol": trade_vol,
            "mid": tick.mid,
            "spread": tick.spread,
            "latency_ms": tick.latency_ms,
        }

        with self._lock:
            self._buffers[tick.symbol].append(record)

        # Check if any buffer hit batch size
        if len(self._buffers[tick.symbol]) >= self._batch_size:
            self._flush_symbol(tick.symbol)

    def _flush_symbol(self, symbol: str) -> int:
        """Flush a single symbol's buffer to Parquet."""
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            logger.error("pyarrow required for tick storage. Run: pip install pyarrow")
            return 0

        with self._lock:
            records = self._buffers.pop(symbol, [])

        if not records:
            return 0

        try:
            # Build Arrow table
            table = pa.Table.from_pylist(records)

            # File naming: SYMBOL_YYYYMMDD.parquet
            safe_name = symbol.replace(":", "_").replace("-", "_")
            date_str = time.strftime("%Y%m%d")
            filename = f"{safe_name}_{date_str}.parquet"
            filepath = self._tick_dir / filename

            # Append to existing file or create new
            if filepath.exists():
                existing = pq.read_table(filepath)
                table = pa.concat_tables([existing, table])

            pq.write_table(table, filepath, compression="snappy")

            count = len(records)
            self._total_written += count
            self._flush_count += 1

            logger.debug("Flushed %d ticks for %s → %s", count, symbol, filename)
            return count

        except Exception as exc:
            logger.error("Flush error for %s: %s", symbol, exc)
            # Put records back to avoid data loss
            with self._lock:
                self._buffers[symbol] = records + self._buffers.get(symbol, [])
            return 0

    def flush_all(self) -> int:
        """Flush all symbol buffers to Parquet."""
        symbols = list(self._buffers.keys())
        total = 0
        for symbol in symbols:
            total += self._flush_symbol(symbol)
        self._last_flush = time.time()
        return total

    def _auto_flush_loop(self) -> None:
        """Periodic auto-flush timer."""
        if not self._running:
            return
        self.flush_all()
        self._timer = threading.Timer(self._flush_interval, self._auto_flush_loop)
        self._timer.daemon = True
        self._timer.start()

    def start_auto_flush(self) -> None:
        """Start periodic auto-flush timer."""
        self._running = True
        self._timer = threading.Timer(self._flush_interval, self._auto_flush_loop)
        self._timer.daemon = True
        self._timer.start()
        logger.info("Auto-flush started (every %ds)", self._flush_interval)

    def stop(self) -> None:
        """Stop auto-flush and flush remaining data."""
        self._running = False
        if self._timer:
            self._timer.cancel()
        remaining = self.flush_all()
        logger.info("Tick storage stopped. Flushed %d remaining ticks.", remaining)

    @property
    def stats(self) -> dict:
        buffered = sum(len(v) for v in self._buffers.values())
        return {
            "total_written": self._total_written,
            "flush_count": self._flush_count,
            "buffered_ticks": buffered,
            "symbols_buffered": len(self._buffers),
            "tick_dir": str(self._tick_dir),
        }
