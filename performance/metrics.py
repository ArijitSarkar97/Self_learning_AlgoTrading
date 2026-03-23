"""Compute live performance metrics from the performance_log table."""

from __future__ import annotations

import numpy as np
from data.storage import database as db


def compute_metrics(ticker: str | None = None) -> dict:
    """
    Compute performance metrics from resolved signals.

    Args:
        ticker: filter to one ticker, or None for all

    Returns:
        dict with: total_trades, win_rate, avg_pnl, sharpe, max_drawdown
    """
    with db.get_connection() as conn:
        sql = """
            SELECT p.outcome, p.pnl_pct, p.ticker
            FROM performance_log p
            WHERE p.outcome IN ('WIN', 'LOSS')
        """
        params = []
        if ticker:
            sql += " AND p.ticker = ?"
            params.append(ticker)
        rows = conn.execute(sql, params).fetchall()

    if not rows:
        return {
            "total_trades": 0,
            "win_rate": 0.0,
            "avg_pnl": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
        }

    pnls = [float(r["pnl_pct"]) for r in rows]
    outcomes = [r["outcome"] for r in rows]

    total = len(pnls)
    wins = sum(1 for o in outcomes if o == "WIN")
    win_rate = wins / total if total else 0.0
    avg_pnl = float(np.mean(pnls))

    # Sharpe (annualised approximation assuming ~26 trades/month)
    if len(pnls) > 1:
        sharpe = avg_pnl / (np.std(pnls) + 1e-8) * np.sqrt(26 * 12)
    else:
        sharpe = 0.0

    # Max drawdown on cumulative P&L curve
    cum = np.cumsum(pnls)
    running_max = np.maximum.accumulate(cum)
    drawdowns = running_max - cum
    max_dd = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

    return {
        "total_trades": total,
        "win_rate": round(win_rate, 4),
        "avg_pnl": round(avg_pnl, 4),
        "sharpe": round(sharpe, 4),
        "max_drawdown": round(max_dd, 4),
    }
