from __future__ import annotations
import asyncio
import logging
from api.websocket.manager import manager

logger = logging.getLogger(__name__)


async def price_feed_loop():
    """Background task: poll Fyers quotes every 3 seconds, broadcast to all WebSocket clients."""
    from config.settings import WATCHLIST, COMMODITY_WATCHLIST

    all_tickers = WATCHLIST + COMMODITY_WATCHLIST

    while True:
        try:
            from data.ingestion.fyers_fetcher import get_quotes_bulk
            quotes = get_quotes_bulk(all_tickers)
            if quotes and manager.active:
                await manager.broadcast({
                    "type": "price_update",
                    "data": quotes,
                })
        except Exception as exc:
            logger.debug("Price feed error: %s", exc)

        await asyncio.sleep(3)
