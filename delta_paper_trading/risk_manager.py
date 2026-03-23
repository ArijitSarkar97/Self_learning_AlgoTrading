"""
Risk Manager — position sizing, daily limits, and trade validation.
Enforces: risk per trade, max daily loss, max trades/day, SL/TP calculation.
"""

from __future__ import annotations
import logging
import time
from datetime import datetime, timezone

from .models import Signal, SignalType, Features, Side
from .config import RiskConfig

logger = logging.getLogger("delta.risk")


class RiskManager:
    """Validate signals and compute position parameters."""

    def __init__(self, cfg: RiskConfig):
        self._cfg = cfg
        self._daily_pnl = 0.0
        self._daily_trades = 0
        self._last_reset_date: str = ""
        self._capital = cfg.capital
        self._available = cfg.capital

    @property
    def capital(self) -> float:
        return self._capital

    @capital.setter
    def capital(self, val: float):
        self._capital = val

    @property
    def available(self) -> float:
        return self._available

    @available.setter
    def available(self, val: float):
        self._available = val

    @property
    def daily_pnl(self) -> float:
        return self._daily_pnl

    @property
    def daily_trades(self) -> int:
        return self._daily_trades

    def record_pnl(self, pnl: float):
        """Record realized P&L from a closed trade."""
        self._check_day_reset()
        self._daily_pnl += pnl

    def record_trade(self):
        """Increment daily trade count."""
        self._check_day_reset()
        self._daily_trades += 1

    def can_trade(self, signal: Signal) -> tuple[bool, str]:
        """
        Check if a trade is allowed under current risk constraints.
        Returns (allowed, reason).
        """
        self._check_day_reset()

        if signal.type == SignalType.FLAT:
            return False, "FLAT signal"

        # Daily loss limit
        max_loss = self._capital * (self._cfg.max_daily_loss_pct / 100)
        if self._daily_pnl <= -max_loss:
            return False, f"Daily loss limit hit ({self._daily_pnl:.2f})"

        # Max trades per day
        if self._daily_trades >= self._cfg.max_trades_per_day:
            return False, f"Max daily trades reached ({self._daily_trades})"

        # Need ATR for position sizing
        if signal.features and signal.features.atr <= 0:
            return False, "ATR not available"

        # Minimum confidence
        if signal.confidence < 0.5:
            return False, f"Low confidence ({signal.confidence:.2f})"

        return True, "OK"

    def compute_position(self, signal: Signal) -> dict:
        """
        Compute position parameters: quantity, SL, TP, trailing SL.
        Returns dict with all parameters, or empty dict if invalid.
        """
        if not signal.features or signal.features.atr <= 0:
            return {}

        price = signal.price
        atr = signal.features.atr

        # Risk amount = capital * risk_per_trade_pct
        risk_amount = self._capital * (self._cfg.risk_per_trade_pct / 100)

        # Stop loss distance = ATR * multiplier
        sl_distance = atr * self._cfg.sl_atr_multiplier

        # Position size = risk_amount / sl_distance
        if sl_distance <= 0:
            return {}
        quantity = risk_amount / sl_distance

        # Cap position at available capital
        position_value = quantity * price
        if position_value > self._available:
            quantity = self._available / price

        if quantity <= 0:
            return {}

        # SL/TP/Trailing based on signal direction
        if signal.type == SignalType.LONG:
            side = Side.BUY
            stop_loss = price - sl_distance
            take_profit = price + sl_distance * self._cfg.tp_risk_multiplier
            trailing_stop = price - atr * self._cfg.trailing_atr_multiplier
        else:
            side = Side.SELL
            stop_loss = price + sl_distance
            take_profit = price - sl_distance * self._cfg.tp_risk_multiplier
            trailing_stop = price + atr * self._cfg.trailing_atr_multiplier

        return {
            "side": side,
            "quantity": round(quantity, 6),
            "stop_loss": round(stop_loss, 2),
            "take_profit": round(take_profit, 2),
            "trailing_stop": round(trailing_stop, 2),
            "risk_amount": round(risk_amount, 2),
            "sl_distance": round(sl_distance, 2),
            "position_value": round(quantity * price, 2),
        }

    # ── Internal ────────────────────────────────────────────────────────

    def _check_day_reset(self):
        """Reset daily counters at midnight UTC."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if today != self._last_reset_date:
            if self._last_reset_date:
                logger.info(
                    "Day reset: previous day P&L=%.2f, trades=%d",
                    self._daily_pnl, self._daily_trades,
                )
            self._daily_pnl = 0.0
            self._daily_trades = 0
            self._last_reset_date = today
