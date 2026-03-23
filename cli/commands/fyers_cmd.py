"""
CLI commands for Fyers integration:
  fyers login      — OAuth login flow
  fyers quote      — real-time price for a ticker
  fyers portfolio  — positions, holdings, funds
  fyers orders     — view today's orders and trades
  fyers buy        — place a BUY order (or dry-run)
  fyers sell       — place a SELL order (or dry-run)
  fyers trade      — run analyze + auto-place order based on signal
"""

import click
from config.logging_config import setup_logging


@click.group("fyers")
def fyers_group() -> None:
    """Fyers broker integration — data, orders, and portfolio."""
    pass


# ── login ─────────────────────────────────────────────────────────────────────

@fyers_group.command("login")
@click.option("--no-browser", is_flag=True, help="Print URL instead of opening browser")
def login(no_browser: bool) -> None:
    """Authenticate with Fyers via OAuth (one-time per day)."""
    setup_logging("WARNING")
    from data.ingestion.fyers_auth import generate_login_url, login as do_login

    click.echo("\nStep 1: Opening Fyers login in your browser...")
    url = generate_login_url(open_browser=not no_browser)

    if no_browser:
        click.echo(f"\nOpen this URL in your browser:\n  {url}\n")
    else:
        click.echo(f"Login URL: {url}\n")

    click.echo("Step 2: After login, Fyers redirects to a URL like:")
    click.echo("  https://trade.fyers.in/api-login/redirect-uri/index.html?auth_code=XXXX&state=...\n")

    auth_code = click.prompt("Paste the auth_code value from the redirect URL")
    auth_code = auth_code.strip()

    try:
        token = do_login(auth_code)
        click.echo(f"\n✓ Authenticated successfully! Token saved to .env")
        click.echo(f"  Token (first 20 chars): {token[:20]}...")
    except Exception as exc:
        click.echo(f"\n✗ Authentication failed: {exc}")


# ── quote ─────────────────────────────────────────────────────────────────────

@fyers_group.command("quote")
@click.argument("tickers", nargs=-1, required=True)
def quote(tickers: tuple[str]) -> None:
    """Get real-time quotes for one or more tickers (e.g. RELIANCE.NS TCS.NS)."""
    setup_logging("WARNING")
    from data.ingestion.fyers_fetcher import get_quotes_bulk

    quotes = get_quotes_bulk(list(tickers))
    if not quotes:
        click.echo("[error] No quotes returned. Are you logged in? Run: python -m cli.main fyers login")
        return

    click.echo(f"\n  {'Ticker':<16} {'LTP':>10} {'Change%':>9} {'High':>10} {'Low':>10} {'Volume':>12}")
    click.echo("  " + "-" * 70)
    for ticker, q in quotes.items():
        chg = q.get("change_pct", 0)
        arrow = "▲" if chg >= 0 else "▼"
        click.echo(
            f"  {ticker:<16} ₹{q['ltp']:>9,.2f} "
            f"{arrow}{abs(chg):>7.2f}% "
            f"₹{q['high']:>9,.2f} ₹{q['low']:>9,.2f} "
            f"{q['volume']:>12,}"
        )
    click.echo()


# ── portfolio ─────────────────────────────────────────────────────────────────

@fyers_group.command("portfolio")
@click.option("--show", type=click.Choice(["all", "positions", "holdings", "funds"],
                                          case_sensitive=False), default="all")
def portfolio(show: str) -> None:
    """Show your Fyers portfolio: positions, holdings, and funds."""
    setup_logging("WARNING")
    from data.ingestion.fyers_fetcher import get_positions, get_holdings, get_funds

    if show in ("all", "funds"):
        funds = get_funds()
        fund_data = funds.get("fund_limit", [{}])
        click.echo("\n  FUNDS:")
        for item in fund_data:
            click.echo(f"    {item.get('title','?'):<30} ₹{item.get('equityAmount', 0):>14,.2f}")

    if show in ("all", "positions"):
        positions = get_positions()
        pos_list = positions.get("netPositions", [])
        click.echo(f"\n  POSITIONS ({len(pos_list)} open):")
        if pos_list:
            click.echo(f"  {'Symbol':<20} {'Qty':>6} {'Entry':>10} {'LTP':>10} {'P&L':>10}")
            click.echo("  " + "-" * 60)
            for p in pos_list:
                pnl = p.get("pl", 0)
                click.echo(
                    f"  {p.get('symbol','?'):<20} "
                    f"{p.get('netQty',0):>6} "
                    f"₹{p.get('avgPrice',0):>9,.2f} "
                    f"₹{p.get('ltp',0):>9,.2f} "
                    f"₹{pnl:>9,.2f}"
                )
        else:
            click.echo("    No open positions.")

    if show in ("all", "holdings"):
        holdings = get_holdings()
        h_list = holdings.get("holdings", [])
        click.echo(f"\n  HOLDINGS ({len(h_list)} stocks):")
        if h_list:
            click.echo(f"  {'Symbol':<20} {'Qty':>6} {'Avg Cost':>10} {'LTP':>10} {'P&L':>10}")
            click.echo("  " + "-" * 60)
            for h in h_list:
                pnl = h.get("pl", 0)
                click.echo(
                    f"  {h.get('symbol','?'):<20} "
                    f"{h.get('quantity',0):>6} "
                    f"₹{h.get('costPrice',0):>9,.2f} "
                    f"₹{h.get('ltp',0):>9,.2f} "
                    f"₹{pnl:>9,.2f}"
                )
        else:
            click.echo("    No holdings.")
    click.echo()


# ── orders ────────────────────────────────────────────────────────────────────

@fyers_group.command("orders")
@click.option("--trades", is_flag=True, help="Show tradebook instead of orderbook")
def orders(trades: bool) -> None:
    """View today's orders or executed trades."""
    setup_logging("WARNING")
    from strategy.order_manager import get_orderbook, get_tradebook

    if trades:
        book = get_tradebook()
        click.echo(f"\n  TRADEBOOK ({len(book)} trades):")
    else:
        book = get_orderbook()
        click.echo(f"\n  ORDERBOOK ({len(book)} orders):")

    if not book:
        click.echo("    No entries.")
        return

    for o in book:
        status = o.get("status", "?")
        sym = o.get("symbol", "?")
        qty = o.get("qty", 0)
        price = o.get("limitPrice") or o.get("tradedPrice", 0)
        side = "BUY" if o.get("side", 1) == 1 else "SELL"
        click.echo(f"    {sym:<22} {side:<5} qty={qty:<6} price=₹{price:<10,.2f} status={status}")
    click.echo()


# ── buy / sell ────────────────────────────────────────────────────────────────

def _manual_order(ticker: str, signal: str, qty: int, price: float, sl: float, tp: float, dry_run: bool) -> None:
    from strategy.order_manager import place_order
    result = place_order(
        ticker=ticker,
        signal=signal,
        entry_price=price,
        stop_loss=sl,
        take_profit=tp,
        position_size_pct=100.0,   # Manual order: use full quantity
        confidence=1.0,            # Manual override — bypass confidence check
        dry_run=dry_run,
    )
    mode = "[DRY RUN] " if dry_run else ""
    click.echo(f"\n{mode}Order result: {result.get('status','?').upper()}")
    click.echo(f"  Message : {result.get('message','')}")
    if result.get("order_id"):
        click.echo(f"  Order ID: {result['order_id']}")
    click.echo()


@fyers_group.command("buy")
@click.argument("ticker")
@click.option("--qty", "-q", type=int, required=True, help="Number of shares")
@click.option("--price", "-p", type=float, required=True, help="Limit price (INR)")
@click.option("--sl", type=float, default=0.0, help="Stop loss price")
@click.option("--tp", type=float, default=0.0, help="Take profit price")
@click.option("--live", is_flag=True, help="Place real order (default: dry run)")
def buy(ticker: str, qty: int, price: float, sl: float, tp: float, live: bool) -> None:
    """Place a manual BUY order on Fyers."""
    setup_logging("WARNING")
    dry = not live
    if live:
        click.confirm(f"Place REAL BUY order: {qty} × {ticker} @ ₹{price:.2f}?", abort=True)
    _manual_order(ticker, "BUY", qty, price, sl or price * 0.99, tp or price * 1.01, dry)


@fyers_group.command("sell")
@click.argument("ticker")
@click.option("--qty", "-q", type=int, required=True)
@click.option("--price", "-p", type=float, required=True)
@click.option("--sl", type=float, default=0.0)
@click.option("--tp", type=float, default=0.0)
@click.option("--live", is_flag=True, help="Place real order (default: dry run)")
def sell(ticker: str, qty: int, price: float, sl: float, tp: float, live: bool) -> None:
    """Place a manual SELL order on Fyers."""
    setup_logging("WARNING")
    dry = not live
    if live:
        click.confirm(f"Place REAL SELL order: {qty} × {ticker} @ ₹{price:.2f}?", abort=True)
    _manual_order(ticker, "SELL", qty, price, sl or price * 1.01, tp or price * 0.99, dry)


# ── trade (analyze + auto-order) ──────────────────────────────────────────────

@fyers_group.command("trade")
@click.argument("ticker")
@click.option("--interval", "-i", default="15m", show_default=True)
@click.option("--live", is_flag=True,
              help="Place real order if signal is strong enough (default: dry run)")
def trade(ticker: str, interval: str, live: bool) -> None:
    """
    Analyze TICKER and automatically place an order if signal confidence
    is above the configured threshold (FYERS_AUTO_ORDER_CONFIDENCE in .env).

    Default: dry run. Add --live to place real orders.
    """
    setup_logging("WARNING")
    from data.storage.database import init_db
    from data.features.pipeline import run_pipeline
    from strategy.signal_generator import generate_signal
    from strategy.output_formatter import format_signal
    from strategy.order_manager import auto_trade_on_signal

    init_db()

    click.echo(f"Fetching data for {ticker}...")
    run_pipeline(ticker, interval=interval, days=5)

    click.echo("Generating signal...")
    result = generate_signal(ticker, interval=interval)
    click.echo(format_signal(result))

    dry_run = not live
    mode = "LIVE" if live else "DRY RUN"
    click.echo(f"Auto-trade ({mode})...")

    if live:
        from config.settings import FYERS_AUTO_ORDER_CONFIDENCE
        click.confirm(
            f"Place REAL ORDER on Fyers if confidence >= {FYERS_AUTO_ORDER_CONFIDENCE:.0%}?",
            abort=True
        )

    order = auto_trade_on_signal(result, dry_run=dry_run)
    status = order.get("status", "?").upper()
    msg    = order.get("message", "")

    click.echo(f"\nOrder status: {status}")
    click.echo(f"  {msg}")
    if order.get("order_id"):
        click.echo(f"  Order ID: {order['order_id']}")
    click.echo()
