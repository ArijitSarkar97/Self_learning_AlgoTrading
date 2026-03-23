"""CLI: start-scheduler — launch the continuous learning scheduler."""

import click
from config.logging_config import setup_logging
from data.storage.database import init_db


@click.command("start-scheduler")
@click.option("--tickers", "-t", multiple=True, help="Override watchlist (repeatable)")
@click.option("--run-now", is_flag=True, help="Run daily cycle immediately on start")
def start_scheduler(tickers: tuple[str], run_now: bool) -> None:
    """Start the continuous learning scheduler (runs indefinitely)."""
    setup_logging("INFO")
    init_db()

    from config.settings import WATCHLIST
    from learning.continuous_loop import start_scheduler as _start, daily_cycle

    watch = list(tickers) if tickers else WATCHLIST
    click.echo(f"Starting scheduler for: {watch}")

    if run_now:
        click.echo("Running immediate data + signal cycle...")
        daily_cycle(watch)

    _start(watch)
