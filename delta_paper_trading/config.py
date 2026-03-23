"""Configuration loader — reads settings.yaml and exposes typed accessors."""

from __future__ import annotations
import os
import yaml
from dataclasses import dataclass, field
from pathlib import Path

_CFG_PATH = Path(__file__).parent / "settings.yaml"


@dataclass(frozen=True)
class WSConfig:
    url: str = "wss://socket.india.delta.exchange"
    reconnect_delay: int = 5
    max_reconnect_attempts: int = 50
    heartbeat_interval: int = 30


@dataclass(frozen=True)
class RiskConfig:
    capital: float = 100_000
    risk_per_trade_pct: float = 1.0
    max_daily_loss_pct: float = 3.0
    max_trades_per_day: int = 3
    sl_atr_multiplier: float = 1.5
    tp_risk_multiplier: float = 2.0
    trailing_atr_multiplier: float = 1.0


@dataclass(frozen=True)
class StrategyConfig:
    ema_fast: int = 20
    ema_slow: int = 50
    rsi_period: int = 14
    rsi_bull: float = 55
    rsi_bear: float = 45
    volume_spike: float = 1.5
    imbalance_threshold: float = 0.2


@dataclass(frozen=True)
class StorageConfig:
    candle_dir: str = "data/delta/candles"
    trade_log: str = "data/delta/trades.csv"
    snapshot_dir: str = "data/delta/snapshots"


@dataclass(frozen=True)
class Settings:
    symbols: list[str] = field(default_factory=lambda: ["BTCUSD", "ETHUSD"])
    timeframes: list[int] = field(default_factory=lambda: [1, 5, 15])
    ws: WSConfig = field(default_factory=WSConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    log_level: str = "INFO"
    log_file: str = "data/delta/system.log"


def load_settings(path: str | Path | None = None) -> Settings:
    """Load settings from YAML file, falling back to defaults."""
    cfg_path = Path(path) if path else _CFG_PATH
    if not cfg_path.exists():
        return Settings()

    with open(cfg_path) as f:
        raw = yaml.safe_load(f) or {}

    ws_raw = raw.get("websocket", {})
    risk_raw = raw.get("risk", {})
    strat_raw = raw.get("strategy", {})
    store_raw = raw.get("storage", {})

    return Settings(
        symbols=raw.get("symbols", ["BTCUSD", "ETHUSD"]),
        timeframes=raw.get("candles", {}).get("timeframes", [1, 5, 15]),
        ws=WSConfig(**{k: v for k, v in ws_raw.items() if k in WSConfig.__dataclass_fields__}),
        risk=RiskConfig(**{k: v for k, v in risk_raw.items() if k in RiskConfig.__dataclass_fields__}),
        strategy=StrategyConfig(**{k: v for k, v in strat_raw.items() if k in StrategyConfig.__dataclass_fields__}),
        storage=StorageConfig(**{k: v for k, v in store_raw.items() if k in StorageConfig.__dataclass_fields__}),
        log_level=raw.get("logging", {}).get("level", "INFO"),
        log_file=raw.get("logging", {}).get("file", "data/delta/system.log"),
    )
