"""Regime detection endpoints."""
from fastapi import APIRouter, Query
from concurrent.futures import ThreadPoolExecutor
import asyncio

from models.regime.detector import detect_regime_for_ticker
from config.settings import WATCHLIST
from config.logging_config import get_logger

logger = get_logger(__name__)
router = APIRouter(tags=["regime"])
_executor = ThreadPoolExecutor(max_workers=3)


@router.get("/regime/{ticker}")
async def get_regime(ticker: str, interval: str = Query("1d"), days: int = Query(90)):
    """Detect market regime for a ticker."""
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(_executor, detect_regime_for_ticker, ticker, interval, days)
    return result


@router.get("/regime/scan/all")
async def scan_regimes():
    """Scan top watchlist tickers for their current regime."""
    loop = asyncio.get_event_loop()
    tickers = WATCHLIST[:20]
    results = []
    for ticker in tickers:
        try:
            r = await loop.run_in_executor(_executor, detect_regime_for_ticker, ticker, "1d", 90)
            results.append(r)
        except Exception as e:
            logger.warning(f"Regime scan failed for {ticker}: {e}")
    return {"results": results}
