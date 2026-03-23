"""Strategy leaderboard and performance attribution endpoints."""
from fastapi import APIRouter

from performance.strategy_tracker import (
    get_leaderboard, get_adaptive_weights, resolve_pending_signals, _load_data,
)
from config.logging_config import get_logger

logger = get_logger(__name__)
router = APIRouter(tags=["strategy-leaderboard"])


@router.get("/strategies/leaderboard")
async def strategy_leaderboard():
    """Get strategy performance leaderboard."""
    return {"leaderboard": get_leaderboard()}


@router.get("/strategies/weights")
async def strategy_weights():
    """Get adaptive strategy weights based on performance."""
    return {"weights": get_adaptive_weights()}


@router.post("/strategies/resolve")
async def resolve_strategies():
    """Resolve pending signals against current prices."""
    from data.ingestion.fyers_fetcher import get_quotes_bulk
    from config.settings import WATCHLIST
    try:
        quotes_raw = get_quotes_bulk(WATCHLIST[:50])
        if quotes_raw:
            # get_quotes_bulk returns {ticker: {ltp: ..., ...}} — extract LTPs
            prices = {t: q["ltp"] for t, q in quotes_raw.items() if q.get("ltp")}
            resolve_pending_signals(prices)
            return {"status": "resolved", "tickers_checked": len(prices)}
    except Exception as e:
        logger.error(f"Strategy resolve failed: {e}")
        return {"status": "error", "detail": str(e)}
    return {"status": "no_quotes"}


@router.get("/strategies/detail/{strategy_name}")
async def strategy_detail(strategy_name: str):
    """Get detailed performance for a specific strategy."""
    data = _load_data()
    s = data.get("strategies", {}).get(strategy_name)
    if not s:
        return {"error": "Strategy not found"}
    total = s.get("wins", 0) + s.get("losses", 0)
    return {
        "strategy": strategy_name,
        "total_signals": s.get("total_signals", 0),
        "wins": s.get("wins", 0),
        "losses": s.get("losses", 0),
        "win_rate": round(s["wins"] / total * 100, 1) if total > 0 else 0,
        "total_pnl": round(s.get("total_pnl", 0), 2),
        "avg_confidence": round(s.get("avg_confidence", 0) * 100, 1),
        "pending": s.get("pending", []),
        "recent_signals": s.get("signals_history", [])[-20:],
    }
