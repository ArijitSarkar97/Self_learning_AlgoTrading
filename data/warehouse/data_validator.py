"""
Data validation engine for OHLCV datasets.

Checks:
    - Missing timestamps / time gaps
    - Duplicate candles
    - Invalid OHLC values (negative, High < Low, etc.)
    - Volume anomalies
    - Data completeness

Returns structured ValidationReport.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from dataclasses import dataclass, field

from config.logging_config import get_logger
from data.warehouse.warehouse_config import get_validation_config

logger = get_logger(__name__)


@dataclass
class ValidationReport:
    """Structured validation result."""
    is_valid: bool = True
    ticker: str = ""
    interval: str = ""
    rows: int = 0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def add_warning(self, msg: str):
        self.warnings.append(msg)

    def add_error(self, msg: str):
        self.errors.append(msg)
        self.is_valid = False

    def summary(self) -> str:
        status = "PASS" if self.is_valid else "FAIL"
        lines = [f"[{status}] {self.ticker} [{self.interval}]: {self.rows} rows"]
        for w in self.warnings:
            lines.append(f"  WARN: {w}")
        for e in self.errors:
            lines.append(f"  ERROR: {e}")
        return "\n".join(lines)


def validate(
    df: pd.DataFrame,
    ticker: str = "",
    interval: str = "",
) -> ValidationReport:
    """
    Validate an OHLCV DataFrame.

    Returns ValidationReport with pass/fail, warnings, and errors.
    """
    cfg = get_validation_config()
    report = ValidationReport(ticker=ticker, interval=interval)

    # ── Empty / too small ────────────────────────────────────────────────
    if df is None or df.empty:
        report.add_error("DataFrame is empty")
        return report

    min_rows = cfg.get("min_rows", 10)
    report.rows = len(df)

    if len(df) < min_rows:
        report.add_error(f"Only {len(df)} rows (minimum: {min_rows})")
        return report

    # ── Required columns ─────────────────────────────────────────────────
    required = {"datetime", "open", "high", "low", "close", "volume"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        report.add_error(f"Missing columns: {missing_cols}")
        return report

    # ── Duplicate timestamps ─────────────────────────────────────────────
    if cfg.get("duplicate_check", True):
        dupes = df["datetime"].duplicated().sum()
        if dupes > 0:
            report.add_warning(f"{dupes} duplicate timestamps found")
            report.stats["duplicates"] = int(dupes)

    # ── Negative / zero prices ───────────────────────────────────────────
    for col in ["open", "high", "low", "close"]:
        neg = (df[col] < 0).sum()
        if neg > 0:
            report.add_error(f"{neg} negative values in '{col}'")

    zero_close = (df["close"] == 0).sum()
    if zero_close > 0:
        report.add_warning(f"{zero_close} rows with close=0")

    # ── OHLC consistency ─────────────────────────────────────────────────
    if cfg.get("ohlc_consistency", True):
        bad_hl = (df["high"] < df["low"]).sum()
        if bad_hl > 0:
            report.add_warning(f"{bad_hl} candles where High < Low")

        bad_ho = (df["high"] < df["open"]).sum()
        bad_hc = (df["high"] < df["close"]).sum()
        bad_lo = (df["low"] > df["open"]).sum()
        bad_lc = (df["low"] > df["close"]).sum()
        inconsistent = bad_ho + bad_hc + bad_lo + bad_lc
        if inconsistent > 0:
            report.add_warning(f"{inconsistent} OHLC consistency violations")

    # ── Negative volume ──────────────────────────────────────────────────
    neg_vol = (df["volume"] < 0).sum()
    if neg_vol > 0:
        report.add_error(f"{neg_vol} negative volume values")

    # ── Time gaps ────────────────────────────────────────────────────────
    if len(df) >= 3:
        dt_sorted = pd.to_datetime(df["datetime"]).sort_values()
        diffs = dt_sorted.diff().dropna()
        if len(diffs) > 0:
            median_gap = diffs.median()
            max_mult = cfg.get("max_gap_multiplier", 5)
            large_gaps = (diffs > median_gap * max_mult).sum()
            if large_gaps > 0:
                report.add_warning(f"{large_gaps} time gaps > {max_mult}x median interval")
                report.stats["large_gaps"] = int(large_gaps)

    # ── Volume spikes ────────────────────────────────────────────────────
    vol_mult = cfg.get("volume_spike_multiplier", 10)
    if len(df) >= 20:
        vol = df["volume"].astype(float)
        vol_avg = vol.rolling(20, min_periods=1).mean()
        spikes = (vol > vol_avg * vol_mult).sum()
        if spikes > 0:
            report.add_warning(f"{spikes} volume spikes > {vol_mult}x average")
            report.stats["volume_spikes"] = int(spikes)

    # ── Summary stats ────────────────────────────────────────────────────
    report.stats["date_range"] = f"{df['datetime'].min()} → {df['datetime'].max()}"
    report.stats["total_rows"] = len(df)
    report.stats["zero_volume_rows"] = int((df["volume"] == 0).sum())

    if report.warnings:
        logger.debug("Validation %s [%s]: %d warnings", ticker, interval, len(report.warnings))
    if report.errors:
        logger.warning("Validation FAILED %s [%s]: %s", ticker, interval, report.errors)

    return report
