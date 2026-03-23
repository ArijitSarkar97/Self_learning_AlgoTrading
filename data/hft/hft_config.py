"""HFT configuration loader."""

from __future__ import annotations
import yaml
from pathlib import Path
from typing import Optional

_CONFIG_PATH = Path(__file__).parent / "config.yaml"
_cache: Optional[dict] = None


def load_config(path: Optional[Path] = None) -> dict:
    global _cache
    if _cache is not None and path is None:
        return _cache
    with open(path or _CONFIG_PATH, "r", encoding="utf-8") as f:
        _cache = yaml.safe_load(f)
    return _cache


def get(section: str, key: str = "", default=None):
    cfg = load_config()
    s = cfg.get(section, {})
    if not key:
        return s
    return s.get(key, default)


def get_symbols() -> list[str]:
    cfg = load_config()
    symbols = []
    for group in cfg.get("symbols", {}).values():
        symbols.extend(group)
    return symbols
