"""
CLI commands for commodity (MCX) trading.

  commodity scan    — scan all commodity watchlist tickers
  commodity quote   — real-time MCX prices
  commodity analyze — strategy for a commodity futures contract
  commodity trade   — analyze + auto-order on Fyers MCX

Supported tickers (.MCX suffix resolves to active front-month contract):
  CRUDEOIL.MCX, GOLD.MCX, SILVER.MCX, NATURALGAS.MCX, COPPER.MCX, ZINC.MCX
"""

import click
from config.logging_config import setup_logging
from data.storage.database import init_db


@click.group("commodity")
def commodity_group() -> None:
    """MCX commodity futures — analysis and trading."""
    pass


@commodity_group.command("quote")
@click.argument("tickers", nargs=-1)
def commodity_quote(tickers: tuple[str]) -> None:
    """Get real-time MCX prices. Defaults to full commodity watchlist."""
    setup_logging("WARNING")
    from config.settings import COMMODITY_WATCHLIST
    from data.ingestion.fyers_fetcher import get_quotes_bulk, to_fyers_symbol

    watch = list(tickers) if tickers else COMMODITY_WATCHLIST
    quotes = get_quotes_bulk(watch)

    if not quotes:
        click.echo("[error] No quotes returned. Run: python -m cli.main fyers login")
        return

    click.echo(f"\n  {'Commodity':<20} {'Active Contract':<26} {'LTP':>10} {'Change%':>9} {'High':>10} {'Low':>10}")
    click.echo("  " + "-" * 88)
    for ticker, q in quotes.items():
        fsym = to_fyers_symbol(ticker)
        chg = q.get("change_pct", 0)
        arrow = "▲" if chg >= 0 else "▼"
        click.echo(
            f"  {ticker:<20} {fsym:<26} "
            f"₹{q['ltp']:>9,.2f} "
            f"{arrow}{abs(chg):>7.2f}% "
            f"₹{q['high']:>9,.2f} ₹{q['low']:>9,.2f}"
        )
    click.echo()


@commodity_group.command("scan")
@click.option("--interval", "-i", default="15m", show_default=True)
def commodity_scan(interval: str) -> None:
    """Generate strategy signals for all MCX commodity watchlist tickers."""
    setup_logging("WARNING")
    from config.settings import COMMODITY_WATCHLIST
    from data.features.pipeline import run_pipeline
    from strategy.signal_generator import generate_signal
    from strategy.output_formatter import format_signal_compact

    init_db()
    click.echo(f"\nScanning {len(COMMODITY_WATCHLIST)} commodities [{interval}]...\n")
    click.echo(f"  {'':2} {'Ticker':<22} {'Sig':<6} {'Conf':>6}  {'Entry':>14}  {'SL':>14}  {'TP':>14}")
    click.echo("  " + "-" * 80)

    for ticker in COMMODITY_WATCHLIST:
        try:
            run_pipeline(ticker, interval=interval, days=30)
            result = generate_signal(ticker, interval=interval)
            click.echo("  " + format_signal_compact(result))
        except Exception as exc:
            click.echo(f"  ✗ {ticker}: {exc}")
    click.echo()


@commodity_group.command("analyze")
@click.argument("ticker")
@click.option("--interval", "-i", default="15m", show_default=True)
@click.option("--fetch/--no-fetch", default=True)
def commodity_analyze(ticker: str, interval: str, fetch: bool) -> None:
    """
    Generate a strategy report for a commodity futures ticker.

    Examples:
      python -m cli.main commodity analyze CRUDEOIL.MCX
      python -m cli.main commodity analyze GOLD.MCX --interval 5m
      python -m cli.main commodity analyze MCX:CRUDEOIL25MARFUT
    """
    setup_logging("WARNING")
    from data.ingestion.fyers_fetcher import to_fyers_symbol, is_commodity

    # Normalise: if user typed just 'CRUDEOIL', append .MCX
    if not ticker.endswith(".MCX") and ":" not in ticker and "." not in ticker:
        ticker = f"{ticker.upper()}.MCX"

    fyers_sym = to_fyers_symbol(ticker)
    click.echo(f"\nCommodity: {ticker}  →  Active contract: {fyers_sym}")

    init_db()

    if fetch:
        click.echo(f"Fetching MCX data [{interval}]...")
        from data.features.pipeline import run_pipeline
        df = run_pipeline(ticker, interval=interval, days=30)
        if df.empty:
            click.echo("[error] No data. Ensure you are logged in: python -m cli.main fyers login")
            return

    click.echo("Generating strategy...")
    from strategy.signal_generator import generate_signal
    from strategy.output_formatter import format_signal

    result = generate_signal(ticker, interval=interval)
    # Annotate with contract info
    result["ticker"] = f"{ticker} ({fyers_sym})"
    click.echo(format_signal(result))


@commodity_group.command("trade")
@click.argument("ticker")
@click.option("--interval", "-i", default="15m", show_default=True)
@click.option("--live", is_flag=True, help="Place real MCX order (default: dry run)")
def commodity_trade(ticker: str, interval: str, live: bool) -> None:
    """
    Analyze a commodity and auto-place an MCX order if confidence is high enough.
    """
    setup_logging("WARNING")
    from data.features.pipeline import run_pipeline
    from strategy.signal_generator import generate_signal
    from strategy.output_formatter import format_signal
    from strategy.order_manager import auto_trade_on_signal
    from data.ingestion.fyers_fetcher import to_fyers_symbol

    if not ticker.endswith(".MCX") and ":" not in ticker and "." not in ticker:
        ticker = f"{ticker.upper()}.MCX"

    fyers_sym = to_fyers_symbol(ticker)
    click.echo(f"Active contract: {fyers_sym}")

    init_db()
    run_pipeline(ticker, interval=interval, days=30)

    result = generate_signal(ticker, interval=interval)
    click.echo(format_signal(result))

    dry_run = not live
    if live:
        from config.settings import FYERS_AUTO_ORDER_CONFIDENCE
        click.confirm(
            f"Place REAL MCX ORDER on Fyers if confidence >= {FYERS_AUTO_ORDER_CONFIDENCE:.0%}?",
            abort=True,
        )

    order = auto_trade_on_signal(result, dry_run=dry_run)
    click.echo(f"\nOrder: {order.get('status','?').upper()} — {order.get('message','')}")
    if order.get("order_id"):
        click.echo(f"Order ID: {order['order_id']}")
    click.echo()
