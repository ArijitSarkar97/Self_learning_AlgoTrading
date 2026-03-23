"""
Live signal performance tracker.

After signals are generated, this module checks open signals against
the latest prices to determine if stop-loss or take-profit was hit.
Updates the performance_log table accordingly.
"""

from __future__ import annotations

from config.logging_config import get_logger
from data.storage import database as db
from data.ingestion.fetcher import fetch_yfinance

logger = get_logger(__name__)


def update_open_signals(ticker: str | None = None) -> int:
    """
    Check all open signals for the given ticker (or all tickers).
    Marks signals as WIN/LOSS if SL or TP was breached.

    Returns the number of signals resolved.
    """
    open_signals = db.get_open_signals(ticker)
    if not open_signals:
        return 0

    resolved = 0
    for sig in open_signals:
        t = sig["ticker"]
        interval = sig.get("interval", "15m")
        entry = sig.get("entry_price") or 0
        sl = sig.get("stop_loss") or 0
        tp = sig.get("take_profit") or 0
        direction = sig.get("signal", "BUY")

        if not entry or (not sl and not tp):
            continue

        # Fetch last few bars since signal was generated
        df = fetch_yfinance(t, interval=interval, days=3)
        if df.empty:
            continue

        sig_time = sig.get("datetime_generated", "")
        try:
            from datetime import datetime
            sig_dt = datetime.fromisoformat(sig_time)
            df_after = df[df["datetime"] >= sig_dt]
        except Exception:
            df_after = df.tail(20)

        if df_after.empty:
            continue

        outcome = None
        pnl = 0.0
        bars_held = len(df_after)

        for _, bar in df_after.iterrows():
            low  = float(bar["low"])
            high = float(bar["high"])

            if direction == "BUY":
                if sl and low <= sl:
                    outcome = "LOSS"
                    pnl = (sl - entry) / entry * 100
                    break
                if tp and high >= tp:
                    outcome = "WIN"
                    pnl = (tp - entry) / entry * 100
                    break
            else:  # SELL
                if sl and high >= sl:
                    outcome = "LOSS"
                    pnl = (entry - sl) / entry * 100
                    break
                if tp and low <= tp:
                    outcome = "WIN"
                    pnl = (entry - tp) / entry * 100
                    break

        if outcome:
            db.log_performance(
                ticker=t,
                signal_id=sig["id"],
                outcome=outcome,
                pnl_pct=pnl,
                bars_held=bars_held,
            )
            logger.info(
                "Signal #%d %s: %s  P&L=%.2f%%",
                sig["id"], t, outcome, pnl
            )
            resolved += 1

    return resolved
