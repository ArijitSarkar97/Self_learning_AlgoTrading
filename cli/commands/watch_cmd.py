"""CLI: watch — manage the watchlist of tracked tickers."""

import click
from config.logging_config import setup_logging
from data.storage.database import init_db


@click.group("watch")
def watch() -> None:
    """Manage the stock watchlist."""
    pass


@watch.command("list")
def list_tickers() -> None:
    """Show all tickers in the current watchlist."""
    from config.settings import WATCHLIST
    setup_logging("WARNING")
    click.echo("\nCurrent watchlist:")
    for t in WATCHLIST:
        click.echo(f"  • {t}")
    click.echo()


@watch.command("scan")
@click.option("--interval", "-i", default="15m", show_default=True)
def scan(interval: str) -> None:
    """Run analyze on all watchlist tickers at once."""
    from config.settings import WATCHLIST
    from data.features.pipeline import run_pipeline
    from strategy.signal_generator import generate_signal
    from strategy.output_formatter import format_signal_compact

    setup_logging("WARNING")
    init_db()

    click.echo(f"\nScanning {len(WATCHLIST)} tickers [{interval}]...\n")
    click.echo(f"  {'':2} {'Ticker':<18} {'Sig':<6} {'Conf':>6}  {'Entry':>14}  {'SL':>14}  {'TP':>14}")
    click.echo("  " + "-" * 75)

    for ticker in WATCHLIST:
        try:
            run_pipeline(ticker, interval=interval, days=5)
            result = generate_signal(ticker, interval=interval)
            click.echo("  " + format_signal_compact(result))
        except Exception as exc:
            click.echo(f"  ✗ {ticker}: {exc}")

    click.echo()
