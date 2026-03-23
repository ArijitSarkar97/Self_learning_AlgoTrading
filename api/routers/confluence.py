"""Multi-timeframe confluence endpoints."""
from fastapi import APIRouter
from concurrent.futures import ThreadPoolExecutor
import asyncio
from strategy.confluence import compute_confluence
from config.settings import WATCHLIST
from config.logging_config import get_logger

logger = get_logger(__name__)
router = APIRouter(tags=["confluence"])
_executor = ThreadPoolExecutor(max_workers=4)


@router.get("/confluence/{ticker}")
async def get_confluence(ticker: str):
    """Get multi-timeframe confluence for a ticker."""
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(_executor, compute_confluence, ticker)
    return result


@router.get("/confluence/scan/all")
async def scan_confluence():
    """Scan top tickers for confluence signals."""
    loop = asyncio.get_event_loop()
    results = []
    tickers = WATCHLIST[:30]

    for ticker in tickers:
        try:
            result = await loop.run_in_executor(_executor, compute_confluence, ticker)
            if result["confluence_level"] not in ("NEUTRAL", "MIXED"):
                results.append(result)
        except Exception as e:
            logger.warning(f"Confluence scan failed for {ticker}: {e}")

    results.sort(key=lambda x: abs(x["confluence_score"]), reverse=True)
    return {"results": results[:20]}
