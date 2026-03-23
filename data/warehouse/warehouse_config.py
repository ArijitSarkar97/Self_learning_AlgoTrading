"""
Configuration loader for the data warehouse.
Reads config.yaml and provides typed access to all settings.
"""

from __future__ import annotations

import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

_CONFIG_PATH = Path(__file__).parent / "config.yaml"
_cached_config: Optional[dict] = None


def load_config(path: Optional[Path] = None) -> dict:
    """Load and cache the warehouse configuration."""
    global _cached_config
    if _cached_config is not None and path is None:
        return _cached_config

    config_path = path or _CONFIG_PATH
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    _cached_config = config
    return config


def get_all_symbols() -> list[str]:
    """Return flat list of all configured symbols."""
    cfg = load_config()
    symbols = []
    for group in cfg.get("symbols", {}).values():
        if isinstance(group, list):
            symbols.extend(group)
    return symbols


def get_symbols_by_group(group: str) -> list[str]:
    """Return symbols for a specific group (nse_equity, mcx_commodity, etc.)."""
    cfg = load_config()
    return cfg.get("symbols", {}).get(group, [])


def get_timeframes() -> list[str]:
    """Return configured timeframes."""
    cfg = load_config()
    return cfg.get("timeframes", ["5m", "15m", "1h", "1d"])


def get_storage_config() -> dict:
    """Return storage paths configuration."""
    cfg = load_config()
    return cfg.get("storage", {})


def get_source_config(source: str) -> dict:
    """Return configuration for a specific data source."""
    cfg = load_config()
    return cfg.get("data_sources", {}).get(source, {})


def get_cleaning_config() -> dict:
    """Return data cleaning configuration."""
    cfg = load_config()
    return cfg.get("cleaning", {})


def get_validation_config() -> dict:
    """Return data validation configuration."""
    cfg = load_config()
    return cfg.get("validation", {})


def get_parquet_root() -> Path:
    """Return the parquet storage root directory."""
    cfg = load_config()
    root = cfg.get("storage", {}).get("parquet_root", "data/warehouse/parquet_store")
    p = Path(root)
    p.mkdir(parents=True, exist_ok=True)
    return p
