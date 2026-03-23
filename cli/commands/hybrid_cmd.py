"""
CLI commands for the Hybrid Institutional Strategy.

  hybrid backtest RELIANCE.NS
  hybrid scan     RELIANCE.NS --interval 15m
  hybrid live     RELIANCE.NS --capital 500000 --dry-run
  hybrid optimize RELIANCE.NS --windows 5
  hybrid importance RELIANCE.NS
"""
import click
from config.logging_config import setup_logging


@click.group("hybrid")
def hybrid_group() -> None:
    """Hybrid institutional strategy (indicators + order-flow + ML)."""
    pass


@hybrid_group.command("backtest")
@click.argument("ticker")
@click.option("--interval", "-i", default="15m", show_default=True)
@click.option("--days",     "-d", type=int, default=59, show_default=True)
@click.option("--capital",  "-c", type=float, default=500_000, show_default=True)
@click.option("--slippage", type=float, default=0.0005, show_default=True)
@click.option("--output",   "-o", default="logs/hybrid/backtest_trades.csv", show_default=True)
def hybrid_backtest(ticker, interval, days, capital, slippage, output):
    """Run historical backtest with ML training and print full metrics."""
    setup_logging("INFO")
    import argparse
    from strategy.hybrid.main import run_backtest

    args = argparse.Namespace(
        ticker=ticker, interval=interval, days=days, capital=capital,
        slippage=slippage, brokerage=0.0003, train_ratio=0.70, output=output,
    )
    run_backtest(args)


@hybrid_group.command("scan")
@click.argument("ticker")
@click.option("--interval", "-i", default="15m", show_default=True)
def hybrid_scan(ticker, interval):
    """Generate a one-shot hybrid signal (trend + volume + ML)."""
    setup_logging("WARNING")
    import argparse
    from strategy.hybrid.main import run_scan

    args = argparse.Namespace(ticker=ticker, interval=interval, days=20)
    run_scan(args)


@hybrid_group.command("live")
@click.argument("ticker")
@click.option("--interval",  "-i", default="15m", show_default=True)
@click.option("--capital",   "-c", type=float, default=500_000, show_default=True)
@click.option("--poll",      type=int, default=60, show_default=True, help="Seconds between cycles")
@click.option("--dry-run/--live", default=True, help="Paper trade (default) or real orders")
@click.option("--ml-model",  default=None, help="Path to saved MLFilter .pkl file")
def hybrid_live(ticker, interval, capital, poll, dry_run, ml_model):
    """Start the live / paper trading loop for a ticker."""
    setup_logging("INFO")
    if not dry_run:
        click.confirm(
            f"This will place REAL orders on Fyers for {ticker}. Continue?",
            abort=True,
        )
    import argparse
    from strategy.hybrid.main import run_live

    args = argparse.Namespace(
        ticker=ticker, interval=interval, capital=capital,
        dry_run=dry_run, poll=poll, ml_model=ml_model,
        output=f"logs/hybrid/live_{ticker}.csv",
    )
    run_live(args)


@hybrid_group.command("optimize")
@click.argument("ticker")
@click.option("--interval", "-i", default="15m", show_default=True)
@click.option("--days",     "-d", type=int, default=59, show_default=True)
@click.option("--windows",  "-w", type=int, default=5, show_default=True)
@click.option("--capital",  "-c", type=float, default=500_000, show_default=True)
def hybrid_optimize(ticker, interval, days, windows, capital):
    """Walk-forward optimisation across multiple time windows."""
    setup_logging("INFO")
    import argparse
    from strategy.hybrid.main import run_optimize

    args = argparse.Namespace(
        ticker=ticker, interval=interval, days=days,
        windows=windows, capital=capital,
    )
    run_optimize(args)


@hybrid_group.command("importance")
@click.argument("ticker")
@click.option("--interval", "-i", default="15m", show_default=True)
@click.option("--days",     "-d", type=int, default=59, show_default=True)
def hybrid_importance(ticker, interval, days):
    """Print ML feature importance ranking for a ticker."""
    setup_logging("WARNING")
    import argparse
    from strategy.hybrid.main import run_importance

    args = argparse.Namespace(ticker=ticker, interval=interval, days=days)
    run_importance(args)
