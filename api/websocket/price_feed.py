from __future__ import annotations
import asyncio
import logging
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

from api.websocket.manager import manager

logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
STOCK_CUTOFF = dtime(15, 40)  # stop hitting Fyers for stocks after 3:40 PM IST
MARKET_DAYS = {0, 1, 2, 3, 4}  # Mon-Fri


def _is_commodity(ticker: str) -> bool:
    return ticker.upper().endswith(".MCX")


def _stock_feed_allowed() -> bool:
    """True if we should still fetch Indian stock prices from Fyers."""
    now = datetime.now(IST)
    if now.weekday() not in MARKET_DAYS:
        return False
    return now.time() < STOCK_CUTOFF


async def price_feed_loop():
    """Background task: poll Fyers quotes every 3 seconds, broadcast to all WebSocket clients."""
    from config.settings import WATCHLIST, COMMODITY_WATCHLIST

    stock_tickers = WATCHLIST
    commodity_tickers = COMMODITY_WATCHLIST
    last_stock_snapshot: dict = {}  # cache last known stock prices for after-hours

    while True:
        try:
            from data.ingestion.fyers_fetcher import get_quotes_bulk

            if _stock_feed_allowed():
                # Market hours: fetch everything
                tickers = stock_tickers + commodity_tickers
                quotes = get_quotes_bulk(tickers)
                if quotes:
                    # Cache stock prices for after-hours display
                    last_stock_snapshot = {
                        k: v for k, v in quotes.items() if not _is_commodity(k)
                    }
            else:
                # After 3:40 PM IST: only fetch commodity prices from Fyers
                quotes = get_quotes_bulk(commodity_tickers) if commodity_tickers else {}
                # Merge with cached stock prices so UI still shows last known
                if last_stock_snapshot:
                    quotes = {**last_stock_snapshot, **quotes}

            if quotes and manager.active:
                await manager.broadcast({
                    "type": "price_update",
                    "data": quotes,
                })
        except Exception as exc:
            logger.debug("Price feed error: %s", exc)

        await asyncio.sleep(3)
