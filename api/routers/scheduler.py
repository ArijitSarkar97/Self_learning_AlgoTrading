"""Scheduler endpoints — manage the auto-scheduler."""
from fastapi import APIRouter

from scheduler.market_scheduler import (
    create_default_scheduler, MarketScheduler,
    is_market_day, is_market_hours, next_market_open,
)
from config.logging_config import get_logger

logger = get_logger(__name__)
router = APIRouter(tags=["scheduler"])

# Global scheduler instance
_scheduler: MarketScheduler | None = None


def get_scheduler() -> MarketScheduler:
    global _scheduler
    if _scheduler is None:
        _scheduler = create_default_scheduler()
    return _scheduler


@router.get("/scheduler/status")
async def scheduler_status():
    """Get scheduler status and task list."""
    s = get_scheduler()
    return s.get_status()


@router.post("/scheduler/start")
async def start_scheduler():
    """Start the market scheduler."""
    import asyncio
    s = get_scheduler()
    if s._running:
        return {"status": "already_running"}
    asyncio.create_task(s.run_loop())
    return {"status": "started"}


@router.post("/scheduler/stop")
async def stop_scheduler():
    """Stop the market scheduler."""
    s = get_scheduler()
    s.stop()
    return {"status": "stopped"}


@router.get("/scheduler/market-status")
async def market_status():
    """Get current market status."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    return {
        "current_time_ist": now.strftime("%H:%M:%S"),
        "is_market_day": is_market_day(now),
        "is_market_hours": is_market_hours(now),
        "next_market_open": next_market_open().isoformat(),
    }
