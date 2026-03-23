"""Data quality validation for OHLCV DataFrames."""

from dataclasses import dataclass, field
import pandas as pd
from config.logging_config import get_logger

logger = get_logger(__name__)

MAX_GAP_BARS = 5          # flag if more than this many consecutive missing bars
VOLUME_SPIKE_FACTOR = 10  # flag if volume > 10× rolling average


@dataclass
class ValidationResult:
    is_valid: bool = True
    warnings: list[str] = field(default_factory=list)
    rows_before: int = 0
    rows_after: int = 0

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)
        logger.warning("Validation: %s", msg)


def validate(df: pd.DataFrame, ticker: str, interval: str) -> ValidationResult:
    """
    Run quality checks on a raw OHLCV DataFrame.

    Checks:
    - Non-empty
    - OHLCV columns present
    - No negative prices or volumes
    - High >= Low, High >= Open/Close
    - Large consecutive time gaps
    - Extreme volume spikes

    Returns a ValidationResult; never raises.
    """
    result = ValidationResult(rows_before=len(df))

    if df.empty:
        result.is_valid = False
        result.add_warning(f"{ticker}: DataFrame is empty")
        return result

    required = {"datetime", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        result.is_valid = False
        result.add_warning(f"{ticker}: Missing columns {missing}")
        return result

    # Drop rows with any null in price columns
    before = len(df)
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    dropped = before - len(df)
    if dropped:
        result.add_warning(f"{ticker}: Dropped {dropped} rows with null values")

    # Negative price guard
    bad_price = df[(df["open"] <= 0) | (df["close"] <= 0) | (df["high"] <= 0) | (df["low"] <= 0)]
    if not bad_price.empty:
        result.add_warning(f"{ticker}: {len(bad_price)} rows with non-positive prices found and dropped")
        df = df.drop(bad_price.index)

    # OHLC consistency
    inconsistent = df[df["high"] < df[["open", "close", "low"]].max(axis=1)]
    if not inconsistent.empty:
        result.add_warning(f"{ticker}: {len(inconsistent)} rows with high < open/close/low (dropped)")
        df = df.drop(inconsistent.index)

    df = df.sort_values("datetime").reset_index(drop=True)

    # Gap detection (only meaningful for intraday where interval is regular)
    if interval != "1d" and len(df) > 1:
        diffs = df["datetime"].diff().dropna()
        median_gap = diffs.median()
        large_gaps = diffs[diffs > median_gap * MAX_GAP_BARS]
        if not large_gaps.empty:
            result.add_warning(
                f"{ticker}: {len(large_gaps)} time gaps > {MAX_GAP_BARS}× median interval detected"
            )

    # Volume spike detection
    if len(df) >= 20:
        rolling_avg = df["volume"].rolling(20, min_periods=5).mean()
        spikes = df[df["volume"] > rolling_avg * VOLUME_SPIKE_FACTOR]
        if not spikes.empty:
            result.add_warning(
                f"{ticker}: {len(spikes)} extreme volume spikes (>{VOLUME_SPIKE_FACTOR}× avg)"
            )

    result.rows_after = len(df)
    return result
