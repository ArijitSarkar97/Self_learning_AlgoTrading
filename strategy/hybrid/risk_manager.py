"""
HybridStrategy — Risk Manager
================================
Enforces institutional-grade risk constraints:

  - Risk per trade : 1% of capital
  - Max daily loss : 3% of starting-day capital
  - Max drawdown   : 10% of peak capital
  - Max open trades: 3 simultaneous positions
  - ATR trailing stop update

Also provides Kelly-fraction position sizing and ATR-based quantity calculation.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

logger = logging.getLogger(__name__)

# ── Default risk parameters ───────────────────────────────────────────────────
RISK_PCT_PER_TRADE  = 0.01   # 1%   of capital risked per trade
MAX_DAILY_LOSS_PCT  = 0.03   # 3%   of start-of-day capital
MAX_DRAWDOWN_PCT    = 0.10   # 10%  from equity peak
MAX_OPEN_TRADES     = 3
ATR_SL_MULT         = 1.5


@dataclass
class TradeRecord:
    """Tracks one live trade for risk accounting."""
    signal:      str
    ticker:      str
    entry:       float
    stop_loss:   float
    take_profit: float
    qty:         int
    atr:         float
    capital_at_risk: float
    open:        bool = True
    pnl:         float = 0.0
    bars_held:   int  = 0


class RiskManager:
    """
    Stateful risk controller.  Must be reset each trading day via ``new_day()``.

    Parameters
    ----------
    capital           : float  Total account capital (₹)
    risk_pct          : float  Fraction of capital risked per trade (default 1%)
    max_daily_loss    : float  Max daily loss as fraction of start capital (default 3%)
    max_drawdown      : float  Max drawdown from equity peak (default 10%)
    max_open_trades   : int    Maximum simultaneous open positions (default 3)
    atr_sl_mult       : float  ATR multiplier used to set stop-loss distance
    """

    def __init__(
        self,
        capital: float           = 500_000.0,
        risk_pct: float          = RISK_PCT_PER_TRADE,
        max_daily_loss: float    = MAX_DAILY_LOSS_PCT,
        max_drawdown: float      = MAX_DRAWDOWN_PCT,
        max_open_trades: int     = MAX_OPEN_TRADES,
        atr_sl_mult: float       = ATR_SL_MULT,
    ) -> None:
        self.capital            = capital
        self.risk_pct           = risk_pct
        self.max_daily_loss     = max_daily_loss
        self.max_drawdown       = max_drawdown
        self.max_open_trades    = max_open_trades
        self.atr_sl_mult        = atr_sl_mult

        # State
        self._equity            = capital
        self._peak_equity       = capital
        self._day_start_equity  = capital
        self._day_pnl           = 0.0
        self._today             = date.today()
        self._open_trades: list[TradeRecord] = []
        self._closed_trades: list[TradeRecord] = []

    # ── Public API ─────────────────────────────────────────────────────────────

    @property
    def equity(self) -> float:
        return self._equity

    @property
    def open_trade_count(self) -> int:
        return len(self._open_trades)

    @property
    def day_pnl(self) -> float:
        return self._day_pnl

    @property
    def drawdown_pct(self) -> float:
        if self._peak_equity <= 0:
            return 0.0
        return (self._peak_equity - self._equity) / self._peak_equity

    def new_day(self) -> None:
        """Call at the start of each trading session to reset daily counters."""
        self._today            = date.today()
        self._day_start_equity = self._equity
        self._day_pnl          = 0.0
        logger.info("RiskManager: new day, equity=%.2f", self._equity)

    # ── Gate checks ───────────────────────────────────────────────────────────

    def can_trade(self) -> tuple[bool, str]:
        """
        Returns (True, '') if a new trade is allowed, else (False, reason).
        Checks: max open, daily loss, drawdown.
        """
        if len(self._open_trades) >= self.max_open_trades:
            return False, f"Max open trades reached ({self.max_open_trades})"

        daily_loss = (self._day_start_equity - self._equity) / max(self._day_start_equity, 1)
        if daily_loss >= self.max_daily_loss:
            return False, f"Daily loss limit hit ({daily_loss:.1%} ≥ {self.max_daily_loss:.0%})"

        if self.drawdown_pct >= self.max_drawdown:
            return False, f"Max drawdown hit ({self.drawdown_pct:.1%} ≥ {self.max_drawdown:.0%})"

        return True, ""

    # ── Position sizing ───────────────────────────────────────────────────────

    def position_size(
        self,
        entry: float,
        stop_loss: float,
        atr: Optional[float] = None,
    ) -> tuple[int, float]:
        """
        Calculate trade quantity and capital-at-risk.

        Uses fixed-fraction (1% rule):
            risk_amount = equity × risk_pct
            stop_distance = abs(entry - stop_loss)
            qty = floor(risk_amount / stop_distance)

        Parameters
        ----------
        entry      : float  Planned entry price
        stop_loss  : float  Planned stop-loss price
        atr        : float  ATR (overrides stop_distance if stop_loss == entry)

        Returns
        -------
        (qty, capital_at_risk)
        """
        risk_amount   = self._equity * self.risk_pct
        stop_distance = abs(entry - stop_loss)
        if stop_distance < 1e-6:
            if atr and atr > 0:
                stop_distance = self.atr_sl_mult * atr
            else:
                logger.warning("Stop distance is zero — skipping position sizing")
                return 0, 0.0

        qty = max(1, int(risk_amount / stop_distance))
        capital_at_risk = qty * stop_distance
        logger.debug("Sizing: entry=%.2f  sl=%.2f  risk=%.2f  qty=%d  risk_₹=%.2f",
                     entry, stop_loss, risk_amount, qty, capital_at_risk)
        return qty, capital_at_risk

    def size_as_pct(self, entry: float, stop_loss: float) -> float:
        """Return position size as % of capital (for display/logging)."""
        stop_distance = abs(entry - stop_loss)
        if stop_distance < 1e-6:
            return 0.0
        notional = (self._equity * self.risk_pct / stop_distance) * entry
        return round(notional / self._equity, 4)

    # ── Trade lifecycle ───────────────────────────────────────────────────────

    def open_trade(self, trade: TradeRecord) -> None:
        """Register a new open trade."""
        self._open_trades.append(trade)
        logger.info("RiskManager: opened %s %s  entry=%.2f  sl=%.2f  tp=%.2f  qty=%d",
                    trade.signal, trade.ticker, trade.entry,
                    trade.stop_loss, trade.take_profit, trade.qty)

    def close_trade(self, trade: TradeRecord, exit_price: float, reason: str = "") -> float:
        """
        Mark a trade as closed, update equity, return PnL.
        """
        if trade.signal == "BUY":
            pnl = (exit_price - trade.entry) * trade.qty
        else:
            pnl = (trade.entry - exit_price) * trade.qty

        trade.pnl  = pnl
        trade.open = False

        self._equity  += pnl
        self._day_pnl += pnl
        self._peak_equity = max(self._peak_equity, self._equity)

        if trade in self._open_trades:
            self._open_trades.remove(trade)
        self._closed_trades.append(trade)

        logger.info("RiskManager: closed %s %s  exit=%.2f  PnL=%.2f  reason=%s",
                    trade.signal, trade.ticker, exit_price, pnl, reason)
        return pnl

    def update_trailing_stop(
        self,
        trade: TradeRecord,
        current_price: float,
        current_atr: float,
        trail_mult: float = 1.5,
    ) -> float:
        """
        Update the trade's stop-loss using ATR trailing logic.
        Returns the new (possibly unchanged) stop-loss.
        """
        if trade.signal == "BUY":
            new_sl = current_price - trail_mult * current_atr
            if new_sl > trade.stop_loss:
                trade.stop_loss = new_sl
        else:
            new_sl = current_price + trail_mult * current_atr
            if new_sl < trade.stop_loss:
                trade.stop_loss = new_sl
        return trade.stop_loss

    # ── Summary ───────────────────────────────────────────────────────────────

    def summary(self) -> dict:
        closed = self._closed_trades
        if not closed:
            return {
                "total_trades": 0,
                "equity": self._equity,
                "total_pnl": 0.0,
                "win_rate": 0.0,
                "max_drawdown_pct": 0.0,
            }
        wins  = [t for t in closed if t.pnl > 0]
        total_pnl = sum(t.pnl for t in closed)
        return {
            "total_trades":     len(closed),
            "win_trades":       len(wins),
            "loss_trades":      len(closed) - len(wins),
            "win_rate":         round(len(wins) / len(closed), 4),
            "total_pnl":        round(total_pnl, 2),
            "avg_win":          round(sum(t.pnl for t in wins) / max(len(wins), 1), 2),
            "avg_loss":         round(sum(t.pnl for t in closed if t.pnl <= 0) / max(len(closed) - len(wins), 1), 2),
            "equity":           round(self._equity, 2),
            "peak_equity":      round(self._peak_equity, 2),
            "max_drawdown_pct": round(self.drawdown_pct, 4),
            "return_pct":       round((self._equity - self.capital) / self.capital, 4),
        }
