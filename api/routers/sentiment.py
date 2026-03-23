"""Sentiment analysis endpoints."""
from fastapi import APIRouter
from concurrent.futures import ThreadPoolExecutor
import asyncio

from data.sentiment.analyzer import analyze_ticker_sentiment, get_market_sentiment
from config.logging_config import get_logger

logger = get_logger(__name__)
router = APIRouter(tags=["sentiment"])
_executor = ThreadPoolExecutor(max_workers=2)


@router.get("/sentiment/{ticker}")
async def get_ticker_sentiment(ticker: str):
    """Get sentiment analysis for a specific ticker."""
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(_executor, analyze_ticker_sentiment, ticker)
    return result


@router.get("/sentiment/market/overview")
async def market_sentiment():
    """Get overall market sentiment."""
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(_executor, get_market_sentiment)
    return result
