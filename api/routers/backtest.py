from __future__ import annotations
import asyncio
from concurrent.futures import ThreadPoolExecutor
from fastapi import APIRouter, HTTPException
from api.schemas.market import BacktestResponse
import logging

router = APIRouter()
logger = logging.getLogger(__name__)
_executor = ThreadPoolExecutor(max_workers=2)


def _run_backtest(ticker: str, interval: str, days: int) -> dict:
    from backtesting_engine.engine import run_backtest
    result = run_backtest(ticker, interval=interval, days=days)
    return {
        "ticker": result.ticker,
        "interval": result.interval,
        "start": result.start,
        "end": result.end,
        "total_return_pct": result.total_return_pct,
        "sharpe_ratio": result.sharpe_ratio,
        "max_drawdown_pct": result.max_drawdown_pct,
        "win_rate": result.win_rate,
        "n_trades": result.n_trades,
        "profit_factor": result.profit_factor,
    }


@router.post("/backtest/{ticker}", response_model=BacktestResponse)
async def run_backtest_endpoint(ticker: str, interval: str = "15m", days: int = 30):
    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(_executor, _run_backtest, ticker, interval, days)
        return BacktestResponse(**result)
    except Exception as exc:
        logger.error("Backtest failed for %s: %s", ticker, exc)
        raise HTTPException(status_code=500, detail=str(exc))
