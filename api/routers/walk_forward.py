"""Walk-forward optimization endpoints."""
from fastapi import APIRouter, Query
from concurrent.futures import ThreadPoolExecutor
import asyncio

from backtesting_engine.walk_forward import run_walk_forward
from config.logging_config import get_logger

logger = get_logger(__name__)
router = APIRouter(tags=["walk-forward"])
_executor = ThreadPoolExecutor(max_workers=2)


@router.post("/walk-forward/{ticker}")
async def walk_forward(
    ticker: str,
    interval: str = Query("15m"),
    total_days: int = Query(180),
    train_days: int = Query(30),
    test_days: int = Query(10),
):
    """Run walk-forward optimization for a ticker."""
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        _executor, run_walk_forward, ticker, interval, total_days, train_days, test_days,
    )
    # Serialize dataclass
    windows_data = []
    for w in result.windows:
        wd = {
            "window_id": w.window_id,
            "train_start": w.train_start,
            "train_end": w.train_end,
            "test_start": w.test_start,
            "test_end": w.test_end,
        }
        if w.test_result:
            wd["result"] = {
                "total_return_pct": w.test_result.total_return_pct,
                "sharpe_ratio": w.test_result.sharpe_ratio,
                "win_rate": w.test_result.win_rate,
                "n_trades": w.test_result.n_trades,
                "max_drawdown_pct": w.test_result.max_drawdown_pct,
            }
        windows_data.append(wd)

    return {
        "ticker": result.ticker,
        "interval": result.interval,
        "total_windows": result.total_windows,
        "windows": windows_data,
        "aggregate_return_pct": result.aggregate_return_pct,
        "aggregate_sharpe": result.aggregate_sharpe,
        "aggregate_win_rate": result.aggregate_win_rate,
        "aggregate_trades": result.aggregate_trades,
        "aggregate_max_drawdown": result.aggregate_max_drawdown,
        "consistency_score": result.consistency_score,
        "strategy_decay": result.strategy_decay,
    }
