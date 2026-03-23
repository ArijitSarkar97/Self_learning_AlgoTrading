from __future__ import annotations
import asyncio
from concurrent.futures import ThreadPoolExecutor
from fastapi import APIRouter
from api.schemas.signal import SignalResponse
import logging

router = APIRouter()
logger = logging.getLogger(__name__)
_executor = ThreadPoolExecutor(max_workers=6)


def _scan_one(ticker: str, interval: str) -> dict | None:
    try:
        from data.storage.database import init_db
        from strategy.signal_generator import generate_signal
        init_db()
        return generate_signal(ticker, interval=interval)
    except Exception as exc:
        logger.warning("Scanner failed for %s: %s", ticker, exc)
        return None


@router.get("/scanner")
async def scanner(interval: str = "15m"):
    from config.settings import WATCHLIST, COMMODITY_WATCHLIST
    all_tickers = WATCHLIST + COMMODITY_WATCHLIST

    loop = asyncio.get_event_loop()
    tasks = [
        loop.run_in_executor(_executor, _scan_one, t, interval)
        for t in all_tickers
    ]
    results = await asyncio.gather(*tasks)

    output = []
    for r in results:
        if r and not r.get("error"):
            output.append(r)

    output.sort(key=lambda x: x.get("confidence", 0), reverse=True)
    return output
