"""
Self-Learning Stock & Commodity Strategy System — CLI entry point.

Usage examples:
    python -m cli.main analyze RELIANCE.NS
    python -m cli.main analyze TCS.NS --interval 5m
    python -m cli.main backtest INFY.NS --days 30
    python -m cli.main train HDFCBANK.NS --full
    python -m cli.main watch scan
    python -m cli.main status
    python -m cli.main start-scheduler --run-now

    # Fyers integration
    python -m cli.main fyers login
    python -m cli.main fyers quote RELIANCE.NS TCS.NS
    python -m cli.main fyers portfolio
    python -m cli.main fyers trade RELIANCE.NS --live
    python -m cli.main fyers buy RELIANCE.NS -q 10 -p 2850 --live

    # Hybrid institutional strategy
    python -m cli.main hybrid scan RELIANCE.NS
    python -m cli.main hybrid backtest RELIANCE.NS --days 59
    python -m cli.main hybrid optimize NIFTY50.NS --windows 5
    python -m cli.main hybrid live CRUDEOIL.MCX --dry-run
"""

import click

from cli.commands.analyze import analyze
from cli.commands.backtest_cmd import backtest
from cli.commands.train_cmd import train
from cli.commands.status_cmd import status
from cli.commands.scheduler_cmd import start_scheduler
from cli.commands.watch_cmd import watch
from cli.commands.fyers_cmd import fyers_group
from cli.commands.commodity_cmd import commodity_group
from cli.commands.hybrid_cmd import hybrid_group


@click.group()
@click.version_option("1.0.0", prog_name="stockai")
def cli() -> None:
    """Self-learning NSE/BSE/MCX intraday strategy system with Fyers integration."""
    pass


cli.add_command(analyze)
cli.add_command(backtest)
cli.add_command(train)
cli.add_command(status)
cli.add_command(start_scheduler)
cli.add_command(watch)
cli.add_command(fyers_group, name="fyers")
cli.add_command(commodity_group, name="commodity")
cli.add_command(hybrid_group, name="hybrid")


if __name__ == "__main__":
    cli()
