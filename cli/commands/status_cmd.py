"""CLI: status — show system overview, model versions, recent signals."""

import click
from config.logging_config import setup_logging
from data.storage.database import init_db


@click.command("status")
@click.option("--ticker", "-t", default=None, help="Filter by ticker")
def status(ticker: str | None) -> None:
    """Show system status: model versions, recent signals, performance."""
    setup_logging("WARNING")
    init_db()

    from data.storage import database as db
    from config.settings import WATCHLIST

    tickers = [ticker] if ticker else WATCHLIST

    lines = [
        "",
        "═" * 65,
        "  SELF-LEARNING STOCK SYSTEM — STATUS",
        "═" * 65,
        "",
        "  MODEL CHAMPIONS:",
        f"  {'Ticker':<18} {'LSTM':>8} {'RF':>8} {'PPO':>8}  {'Sharpe(RF)':>12}",
        "  " + "-" * 58,
    ]

    for t in tickers:
        lstm_info = db.get_champion_info(t, "lstm")
        rf_info   = db.get_champion_info(t, "rf")
        ppo_info  = db.get_champion_info(t, "ppo")

        lstm_v = f"v{lstm_info['version']}" if lstm_info else "none"
        rf_v   = f"v{rf_info['version']}"   if rf_info   else "none"
        ppo_v  = f"v{ppo_info['version']}"  if ppo_info  else "none"
        sharpe = f"{rf_info['sharpe_ratio']:.3f}" if rf_info and rf_info.get("sharpe_ratio") else "—"

        lines.append(f"  {t:<18} {lstm_v:>8} {rf_v:>8} {ppo_v:>8}  {sharpe:>12}")

    lines += ["", "  RECENT SIGNALS (last 10):"]

    with db.get_connection() as conn:
        rows = conn.execute(
            """
            SELECT ticker, datetime_generated, interval, signal, confidence, entry_price
            FROM signals
            ORDER BY datetime_generated DESC LIMIT 10
            """
        ).fetchall()

    if rows:
        lines.append(f"  {'Time':<20} {'Ticker':<16} {'Int':>5} {'Sig':>5} {'Conf':>7} {'Entry':>12}")
        lines.append("  " + "-" * 67)
        for row in rows:
            dt = str(row["datetime_generated"])[:16]
            conf = f"{row['confidence'] * 100:.0f}%"
            entry = f"₹{row['entry_price']:,.2f}" if row["entry_price"] else "—"
            lines.append(
                f"  {dt:<20} {row['ticker']:<16} {row['interval']:>5} "
                f"{row['signal']:>5} {conf:>7} {entry:>12}"
            )
    else:
        lines.append("  No signals generated yet.")

    lines += [
        "",
        "  PERFORMANCE SUMMARY:",
    ]

    with db.get_connection() as conn:
        perf = conn.execute(
            """
            SELECT outcome, COUNT(*) as cnt, AVG(pnl_pct) as avg_pnl
            FROM performance_log
            GROUP BY outcome
            """
        ).fetchall()

    if perf:
        for row in perf:
            lines.append(f"    {row['outcome']:<6}: {row['cnt']:>4} trades  avg P&L: {(row['avg_pnl'] or 0):.2f}%")
    else:
        lines.append("    No closed trades yet.")

    lines += ["", "═" * 65, ""]
    click.echo("\n".join(lines))
