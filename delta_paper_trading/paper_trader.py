"""
Paper Trading Engine — simulates trade execution, tracks open/closed positions,
manages trailing stops, and computes performance metrics.
"""

from __future__ import annotations
import logging
import time
import numpy as np
from typing import Optional

from .models import PaperTrade, Signal, SignalType, Side, TradeStatus, PortfolioSnapshot
from .risk_manager import RiskManager

logger = logging.getLogger("delta.trader")

# Simulated fee (taker fee on Delta India ~ 0.05%)
TAKER_FEE_PCT = 0.05


class PaperTrader:
    """Manage paper trades with realistic simulation."""

    def __init__(self, risk_mgr: RiskManager):
        self._risk = risk_mgr
        self._open_trades: list[PaperTrade] = []
        self._closed_trades: list[PaperTrade] = []
        self._callbacks: list = []
        self._equity_curve: list[tuple[float, float]] = []  # (timestamp, equity)

    # ── Public API ──────────────────────────────────────────────────────

    @property
    def open_trades(self) -> list[PaperTrade]:
        return list(self._open_trades)

    @property
    def closed_trades(self) -> list[PaperTrade]:
        return list(self._closed_trades)

    @property
    def open_count(self) -> int:
        return len(self._open_trades)

    def on_trade_event(self, callback):
        """Register callback for trade open/close events."""
        self._callbacks.append(callback)

    def has_position(self, symbol: str) -> bool:
        return any(t.symbol == symbol for t in self._open_trades)

    def execute_signal(self, signal: Signal) -> PaperTrade | None:
        """
        Attempt to execute a signal as a paper trade.
        Returns the trade if executed, None if rejected.
        """
        # Check risk constraints
        allowed, reason = self._risk.can_trade(signal)
        if not allowed:
            logger.debug("Signal rejected for %s: %s", signal.symbol, reason)
            return None

        # Already have a position in this symbol
        if self.has_position(signal.symbol):
            logger.debug("Already have position in %s", signal.symbol)
            return None

        # Compute position parameters
        params = self._risk.compute_position(signal)
        if not params:
            logger.debug("Cannot compute position for %s", signal.symbol)
            return None

        # Create paper trade
        trade = PaperTrade(
            symbol=signal.symbol,
            side=params["side"],
            entry_price=signal.price,
            quantity=params["quantity"],
            stop_loss=params["stop_loss"],
            take_profit=params["take_profit"],
            trailing_stop=params["trailing_stop"],
            entry_time=time.time(),
            current_price=signal.price,
            fees=params["position_value"] * TAKER_FEE_PCT / 100,
            signal_reason=signal.reason,
        )

        # Deduct capital
        self._risk.available -= params["position_value"]
        self._risk.record_trade()
        self._open_trades.append(trade)

        logger.info(
            "TRADE OPEN %s %s %s qty=%.6f @ %.2f SL=%.2f TP=%.2f",
            trade.id, trade.symbol, trade.side.value,
            trade.quantity, trade.entry_price,
            trade.stop_loss, trade.take_profit,
        )

        self._fire_event("open", trade)
        return trade

    def update_prices(self, prices: dict[str, float]):
        """
        Update all open positions with latest prices.
        Check SL/TP/trailing stop hits.
        """
        for trade in list(self._open_trades):
            price = prices.get(trade.symbol)
            if price is None or price <= 0:
                continue

            trade.current_price = price
            self._update_pnl(trade)
            self._update_trailing_stop(trade)

            # Check exit conditions
            if self._check_stop_loss(trade) or self._check_take_profit(trade):
                self._close_trade(trade, price)

        # Record equity
        self._record_equity()

    def close_position(self, symbol: str, price: float | None = None) -> PaperTrade | None:
        """Manually close a position."""
        for trade in self._open_trades:
            if trade.symbol == symbol:
                exit_price = price or trade.current_price
                trade.status = TradeStatus.MANUAL_CLOSE
                self._close_trade(trade, exit_price)
                return trade
        return None

    def get_snapshot(self) -> PortfolioSnapshot:
        """Get current portfolio state."""
        unrealized = sum(t.pnl for t in self._open_trades)
        realized = sum(t.pnl for t in self._closed_trades)
        wins = [t for t in self._closed_trades if t.pnl > 0]
        total_closed = len(self._closed_trades)
        win_rate = len(wins) / total_closed if total_closed > 0 else 0

        # Sharpe from closed trade P&Ls
        if total_closed >= 2:
            pnls = np.array([t.pnl for t in self._closed_trades])
            sharpe = float(np.mean(pnls) / np.std(pnls) * np.sqrt(252)) if np.std(pnls) > 0 else 0
        else:
            sharpe = 0

        # Max drawdown from equity curve
        max_dd = self._compute_max_drawdown()

        return PortfolioSnapshot(
            timestamp=time.time(),
            capital=self._risk.capital,
            available=self._risk.available,
            unrealized_pnl=round(unrealized, 2),
            realized_pnl=round(realized, 2),
            open_trades=len(self._open_trades),
            closed_trades=total_closed,
            win_rate=round(win_rate, 4),
            sharpe=round(sharpe, 2),
            max_drawdown_pct=round(max_dd, 2),
            daily_pnl=round(self._risk.daily_pnl, 2),
            daily_trades=self._risk.daily_trades,
        )

    @property
    def equity_curve(self) -> list[tuple[float, float]]:
        return list(self._equity_curve)

    # ── Serialization ───────────────────────────────────────────────────

    def to_dict(self) -> dict:
        snap = self.get_snapshot()
        return {
            "capital": snap.capital,
            "available": snap.available,
            "unrealized_pnl": snap.unrealized_pnl,
            "realized_pnl": snap.realized_pnl,
            "total_pnl": round(snap.unrealized_pnl + snap.realized_pnl, 2),
            "open_trades": [t.to_dict() for t in self._open_trades],
            "closed_trades": [t.to_dict() for t in self._closed_trades[-50:]],
            "win_rate": snap.win_rate,
            "sharpe": snap.sharpe,
            "max_drawdown_pct": snap.max_drawdown_pct,
            "daily_pnl": snap.daily_pnl,
            "daily_trades": snap.daily_trades,
            "equity_curve": [{"time": t, "equity": e} for t, e in self._equity_curve[-200:]],
        }

    def load_state(self, data: dict):
        """Restore state from serialized dict."""
        self._risk.capital = data.get("capital", self._risk.capital)
        self._risk.available = data.get("available", self._risk.available)
        # Trades are not restored — start fresh on each run

    # ── Internal ────────────────────────────────────────────────────────

    def _update_pnl(self, trade: PaperTrade):
        """Recalculate P&L for an open trade."""
        if trade.side == Side.BUY:
            raw_pnl = (trade.current_price - trade.entry_price) * trade.quantity
        else:
            raw_pnl = (trade.entry_price - trade.current_price) * trade.quantity
        trade.pnl = round(raw_pnl - trade.fees, 2)
        trade.pnl_pct = round(raw_pnl / (trade.entry_price * trade.quantity) * 100, 4) if trade.entry_price > 0 else 0

    def _update_trailing_stop(self, trade: PaperTrade):
        """Move trailing stop in favorable direction only."""
        if trade.side == Side.BUY:
            # Trail up
            atr_trail = trade.current_price - (trade.entry_price - trade.trailing_stop)
            new_trail = max(trade.trailing_stop, atr_trail)
            # Never move trailing stop below original stop loss
            trade.trailing_stop = max(new_trail, trade.stop_loss)
        else:
            # Trail down
            atr_trail = trade.current_price + (trade.trailing_stop - trade.entry_price)
            new_trail = min(trade.trailing_stop, atr_trail)
            trade.trailing_stop = min(new_trail, trade.stop_loss)

    def _check_stop_loss(self, trade: PaperTrade) -> bool:
        """Check if stop loss or trailing stop was hit."""
        if trade.side == Side.BUY:
            # Use the higher of SL and trailing stop
            effective_sl = max(trade.stop_loss, trade.trailing_stop)
            return trade.current_price <= effective_sl
        else:
            effective_sl = min(trade.stop_loss, trade.trailing_stop)
            return trade.current_price >= effective_sl

    def _check_take_profit(self, trade: PaperTrade) -> bool:
        if trade.side == Side.BUY:
            return trade.current_price >= trade.take_profit
        else:
            return trade.current_price <= trade.take_profit

    def _close_trade(self, trade: PaperTrade, exit_price: float):
        """Finalize and close a trade."""
        trade.exit_price = exit_price
        trade.current_price = exit_price
        trade.exit_time = time.time()

        # Add exit fees
        trade.fees += trade.quantity * exit_price * TAKER_FEE_PCT / 100

        # Final P&L
        self._update_pnl(trade)

        if trade.status == TradeStatus.OPEN:
            trade.status = TradeStatus.WIN if trade.pnl > 0 else TradeStatus.LOSS

        # Return capital
        self._risk.available += trade.quantity * trade.entry_price + trade.pnl
        self._risk.record_pnl(trade.pnl)

        # Move to closed
        self._open_trades.remove(trade)
        self._closed_trades.append(trade)

        logger.info(
            "TRADE CLOSE %s %s %s PnL=%.2f (%.2f%%) [%s]",
            trade.id, trade.symbol, trade.status.value,
            trade.pnl, trade.pnl_pct, trade.signal_reason,
        )
        self._fire_event("close", trade)

    def _record_equity(self):
        """Snapshot current equity."""
        unrealized = sum(t.pnl for t in self._open_trades)
        equity = self._risk.available + sum(
            t.entry_price * t.quantity for t in self._open_trades
        ) + unrealized
        self._equity_curve.append((time.time(), round(equity, 2)))
        # Keep last 5000 points
        if len(self._equity_curve) > 5000:
            self._equity_curve = self._equity_curve[-5000:]

    def _compute_max_drawdown(self) -> float:
        if len(self._equity_curve) < 2:
            return 0.0
        equities = np.array([e for _, e in self._equity_curve])
        peaks = np.maximum.accumulate(equities)
        dd = (peaks - equities) / peaks * 100
        return float(np.max(dd))

    def _fire_event(self, event_type: str, trade: PaperTrade):
        for cb in self._callbacks:
            try:
                cb(event_type, trade)
            except Exception:
                logger.exception("Trade event callback error")
