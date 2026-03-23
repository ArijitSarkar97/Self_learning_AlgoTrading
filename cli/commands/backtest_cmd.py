"""CLI: backtest <TICKER> — run walk-forward backtest and show results."""

import click
from config.logging_config import setup_logging
from data.storage.database import init_db


@click.command("backtest")
@click.argument("ticker")
@click.option("--days", "-d", default=30, show_default=True,
              help="Number of days of history to backtest on")
@click.option("--interval", "-i", default="15m", show_default=True)
@click.option("--cash", default=100_000, show_default=True,
              help="Starting capital in INR")
def backtest(ticker: str, days: int, interval: str, cash: float) -> None:
    """Run a backtest on TICKER using the indicator strategy."""
    setup_logging("WARNING")
    init_db()

    click.echo(f"Running backtest: {ticker} [{interval}] — last {days} days ...")
    from backtesting_engine.engine import run_backtest

    try:
        result = run_backtest(ticker, interval=interval, days=days, cash=cash)
    except Exception as exc:
        click.echo(f"[error] Backtest failed: {exc}")
        return

    lines = [
        "",
        "═" * 50,
        f"  BACKTEST RESULTS: {ticker}",
        f"  Period: {result.start} → {result.end}  [{interval}]",
        "═" * 50,
        f"  Total Return:   {result.total_return_pct:+.2f}%",
        f"  Sharpe Ratio:   {result.sharpe_ratio:.3f}",
        f"  Max Drawdown:   {result.max_drawdown_pct:.2f}%",
        f"  Win Rate:       {result.win_rate * 100:.1f}%",
        f"  Total Trades:   {result.n_trades}",
        f"  Profit Factor:  {result.profit_factor:.2f}",
        "═" * 50,
        "",
    ]
    click.echo("\n".join(lines))
