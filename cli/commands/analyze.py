"""CLI: analyze <TICKER> — generate and display a trading strategy."""

import click
from config.logging_config import setup_logging
from data.storage.database import init_db


@click.command("analyze")
@click.argument("ticker")
@click.option("--interval", "-i", default="15m", show_default=True,
              help="Candle interval: 5m, 15m, 1d, etc.")
@click.option("--fetch/--no-fetch", default=True, show_default=True,
              help="Refresh data before generating signal")
@click.option("--verbose", "-v", is_flag=True, help="Show debug logs")
def analyze(ticker: str, interval: str, fetch: bool, verbose: bool) -> None:
    """Generate a trading strategy report for TICKER (e.g. RELIANCE.NS)."""
    setup_logging("DEBUG" if verbose else "WARNING")
    init_db()

    if not ticker.endswith(".NS") and not ticker.endswith(".BO"):
        click.echo(f"[hint] Add .NS suffix for NSE (e.g. {ticker}.NS) or .BO for BSE")

    if fetch:
        click.echo(f"Fetching latest data for {ticker}...")
        from data.features.pipeline import run_pipeline
        df = run_pipeline(ticker, interval=interval, days=10)
        if df.empty:
            click.echo(f"[error] Could not fetch data for {ticker}. Check ticker symbol.")
            return

    click.echo(f"Generating strategy for {ticker} [{interval}]...")
    from strategy.signal_generator import generate_signal
    from strategy.output_formatter import format_signal

    result = generate_signal(ticker, interval=interval)
    click.echo(format_signal(result))
