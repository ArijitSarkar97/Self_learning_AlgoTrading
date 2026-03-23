"""
Data Storage — persists candles to Parquet, trades to CSV, snapshots to JSON.
Supports replay from stored data.
"""

from __future__ import annotations
import csv
import json
import logging
import os
import time
from pathlib import Path
from typing import Optional

from .models import Candle, PaperTrade
from .config import StorageConfig

logger = logging.getLogger("delta.storage")


class DataStorage:
    """Persist and retrieve trading data."""

    def __init__(self, cfg: StorageConfig, base_dir: str = "."):
        self._cfg = cfg
        self._base = Path(base_dir)
        self._candle_dir = self._base / cfg.candle_dir
        self._trade_log = self._base / cfg.trade_log
        self._snapshot_dir = self._base / cfg.snapshot_dir

        # Create directories
        self._candle_dir.mkdir(parents=True, exist_ok=True)
        self._trade_log.parent.mkdir(parents=True, exist_ok=True)
        self._snapshot_dir.mkdir(parents=True, exist_ok=True)

        # Initialize trade CSV with header if it doesn't exist
        if not self._trade_log.exists():
            self._write_trade_header()

    # ── Candles ─────────────────────────────────────────────────────────

    def save_candles(self, symbol: str, timeframe: int, candles: list[Candle]):
        """Save candles to Parquet file."""
        if not candles:
            return

        try:
            import pandas as pd

            records = [c.to_dict() for c in candles]
            df = pd.DataFrame(records)
            fname = f"{symbol}_{timeframe}m.parquet"
            path = self._candle_dir / fname
            df.to_parquet(path, index=False, engine="pyarrow")
            logger.debug("Saved %d candles to %s", len(candles), path)
        except ImportError:
            # Fallback to JSON if pyarrow not available
            fname = f"{symbol}_{timeframe}m.json"
            path = self._candle_dir / fname
            with open(path, "w") as f:
                json.dump([c.to_dict() for c in candles], f)
            logger.debug("Saved %d candles to %s (JSON fallback)", len(candles), path)
        except Exception:
            logger.exception("Failed to save candles for %s %dm", symbol, timeframe)

    def load_candles(self, symbol: str, timeframe: int) -> list[Candle]:
        """Load candles from storage."""
        try:
            import pandas as pd

            path = self._candle_dir / f"{symbol}_{timeframe}m.parquet"
            if not path.exists():
                return []
            df = pd.read_parquet(path)
            return [
                Candle(
                    symbol=row["symbol"],
                    timeframe=row["timeframe"],
                    timestamp=row["timestamp"],
                    open=row["open"],
                    high=row["high"],
                    low=row["low"],
                    close=row["close"],
                    volume=row["volume"],
                    trades=row.get("trades", 0),
                    vwap=row.get("vwap", 0),
                    complete=row.get("complete", True),
                )
                for _, row in df.iterrows()
            ]
        except ImportError:
            path = self._candle_dir / f"{symbol}_{timeframe}m.json"
            if not path.exists():
                return []
            with open(path) as f:
                records = json.load(f)
            return [Candle(**r) for r in records]
        except Exception:
            logger.exception("Failed to load candles for %s %dm", symbol, timeframe)
            return []

    # ── Trades ──────────────────────────────────────────────────────────

    def log_trade(self, trade: PaperTrade):
        """Append a closed trade to the CSV log."""
        try:
            with open(self._trade_log, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    trade.id,
                    trade.symbol,
                    trade.side.value,
                    trade.entry_price,
                    trade.exit_price,
                    trade.quantity,
                    trade.stop_loss,
                    trade.take_profit,
                    trade.entry_time,
                    trade.exit_time,
                    trade.pnl,
                    trade.pnl_pct,
                    trade.fees,
                    trade.status.value,
                    trade.signal_reason,
                ])
        except Exception:
            logger.exception("Failed to log trade %s", trade.id)

    def load_trade_log(self) -> list[dict]:
        """Load trade history from CSV."""
        if not self._trade_log.exists():
            return []
        trades = []
        try:
            with open(self._trade_log, newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    trades.append(row)
        except Exception:
            logger.exception("Failed to load trade log")
        return trades

    # ── Snapshots ───────────────────────────────────────────────────────

    def save_snapshot(self, data: dict, label: str = "portfolio"):
        """Save a JSON snapshot."""
        try:
            fname = f"{label}_{int(time.time())}.json"
            path = self._snapshot_dir / fname
            with open(path, "w") as f:
                json.dump(data, f, indent=2, default=str)
        except Exception:
            logger.exception("Failed to save snapshot")

    def save_state(self, data: dict):
        """Save current system state (overwrite)."""
        try:
            path = self._snapshot_dir / "state.json"
            with open(path, "w") as f:
                json.dump(data, f, indent=2, default=str)
        except Exception:
            logger.exception("Failed to save state")

    def load_state(self) -> dict:
        """Load last saved system state."""
        path = self._snapshot_dir / "state.json"
        if not path.exists():
            return {}
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            logger.exception("Failed to load state")
            return {}

    # ── Internal ────────────────────────────────────────────────────────

    def _write_trade_header(self):
        with open(self._trade_log, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "id", "symbol", "side", "entry_price", "exit_price",
                "quantity", "stop_loss", "take_profit", "entry_time",
                "exit_time", "pnl", "pnl_pct", "fees", "status", "reason",
            ])
