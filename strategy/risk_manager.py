"""
Risk management: calculates stop-loss, take-profit, and position size.

Based on ATR (Average True Range) for dynamic, volatility-adjusted levels.
Position sizing uses a half-Kelly criterion approximation.
"""

from __future__ import annotations

from config.settings import ATR_SL_MULTIPLIER, ATR_TP_MULTIPLIER, KELLY_FRACTION
from config.logging_config import get_logger

logger = get_logger(__name__)


def calculate_levels(
    signal: str,
    entry_price: float,
    atr: float,
    sl_multiplier: float = ATR_SL_MULTIPLIER,
    tp_multiplier: float = ATR_TP_MULTIPLIER,
) -> tuple[float, float]:
    """
    Calculate stop-loss and take-profit prices.

    BUY:
        stop_loss   = entry - ATR × sl_multiplier
        take_profit = entry + ATR × tp_multiplier

    SELL (short):
        stop_loss   = entry + ATR × sl_multiplier
        take_profit = entry - ATR × tp_multiplier

    Returns:
        (stop_loss, take_profit)
    """
    if entry_price <= 0:
        # No valid price — return zeros to avoid nonsensical levels
        return 0.0, 0.0

    if atr <= 0:
        # Fallback: 0.5% SL, 1% TP
        if signal == "BUY":
            return entry_price * 0.995, entry_price * 1.01
        else:
            return entry_price * 1.005, entry_price * 0.99

    if signal == "BUY":
        sl = entry_price - atr * sl_multiplier
        tp = entry_price + atr * tp_multiplier
    else:  # SELL
        sl = entry_price + atr * sl_multiplier
        tp = entry_price - atr * tp_multiplier

    return round(sl, 2), round(tp, 2)


def calculate_position_size(
    win_rate: float,
    reward_risk_ratio: float,
    kelly_fraction: float = KELLY_FRACTION,
) -> float:
    """
    Half-Kelly criterion for position sizing.

    f* = (win_rate - (1 - win_rate) / RR) × kelly_fraction

    Args:
        win_rate           : historical win rate (0–1)
        reward_risk_ratio  : average reward / average risk (e.g. 1.5)
        kelly_fraction     : fractional Kelly to reduce variance (default 0.5)

    Returns:
        position size as fraction of capital (clamped to 2–20%)
    """
    if win_rate <= 0 or reward_risk_ratio <= 0:
        return 0.05   # default 5%

    loss_rate = 1 - win_rate
    kelly = win_rate - loss_rate / max(reward_risk_ratio, 0.01)
    size = kelly * kelly_fraction

    # Clamp to sane range
    size = max(0.02, min(size, 0.20))
    return round(size, 4)


def get_risk_metrics(
    signal: str,
    entry_price: float,
    atr: float,
    win_rate: float = 0.55,
) -> dict:
    """
    Compute all risk metrics in one call.

    Returns dict with: stop_loss, take_profit, sl_pct, tp_pct,
                       rr_ratio, position_size_pct
    """
    sl, tp = calculate_levels(signal, entry_price, atr)

    if entry_price == 0:
        sl_pct = tp_pct = 0.0
    elif signal == "BUY":
        sl_pct = (sl - entry_price) / entry_price * 100
        tp_pct = (tp - entry_price) / entry_price * 100
    else:
        sl_pct = (entry_price - sl) / entry_price * 100
        tp_pct = (entry_price - tp) / entry_price * 100

    rr = abs(tp_pct / sl_pct) if sl_pct != 0 else 1.0
    position_size = calculate_position_size(win_rate, rr)

    return {
        "stop_loss": sl,
        "take_profit": tp,
        "sl_pct": round(sl_pct, 2),
        "tp_pct": round(tp_pct, 2),
        "rr_ratio": round(rr, 2),
        "position_size_pct": round(position_size * 100, 1),
    }
