"""
Auto-Scheduler — market-hours-aware task scheduling.

Schedule:
  Pre-market  (8:45 IST):  Fetch overnight data, retrain if Monday
  Market open (9:15 IST):  Start live feed, activate signals
  Intraday    (every 15m): Refresh signals, check SL/TP, send alerts
  Post-market (15:45 IST): Log performance, generate daily report
  Weekly      (Monday 8:30): Full model retrain
"""
from __future__ import annotations

import asyncio
import threading
from datetime import datetime, time as dtime, timedelta
from typing import Callable, Optional
from zoneinfo import ZoneInfo

from config.logging_config import get_logger

logger = get_logger(__name__)

IST = ZoneInfo("Asia/Kolkata")

# Market schedule (IST)
PREMARKET_TIME = dtime(8, 45)
MARKET_OPEN = dtime(9, 15)
MARKET_CLOSE = dtime(15, 30)
POSTMARKET_TIME = dtime(15, 45)

# Days the market is open (Mon=0 .. Fri=4)
MARKET_DAYS = {0, 1, 2, 3, 4}


def is_market_day(dt: Optional[datetime] = None) -> bool:
    """Check if given datetime (or now) is a market day."""
    if dt is None:
        dt = datetime.now(IST)
    return dt.weekday() in MARKET_DAYS


def is_market_hours(dt: Optional[datetime] = None) -> bool:
    """Check if currently within market hours."""
    if dt is None:
        dt = datetime.now(IST)
    if not is_market_day(dt):
        return False
    return MARKET_OPEN <= dt.time() <= MARKET_CLOSE


def next_market_open() -> datetime:
    """Get the next market open datetime."""
    now = datetime.now(IST)
    candidate = now.replace(hour=9, minute=15, second=0, microsecond=0)

    if now.time() > MARKET_CLOSE or not is_market_day(now):
        # Move to next weekday
        candidate += timedelta(days=1)
        while candidate.weekday() not in MARKET_DAYS:
            candidate += timedelta(days=1)

    return candidate


class ScheduledTask:
    """A task that runs at specific times or intervals."""

    def __init__(self, name: str, func: Callable, interval_minutes: int = 0,
                 run_at: Optional[dtime] = None, market_hours_only: bool = True,
                 market_days_only: bool = True):
        self.name = name
        self.func = func
        self.interval_minutes = interval_minutes
        self.run_at = run_at
        self.market_hours_only = market_hours_only
        self.market_days_only = market_days_only
        self.last_run: Optional[datetime] = None
        self.run_count = 0
        self.errors = 0

    def should_run(self, now: datetime) -> bool:
        """Check if this task should run now."""
        if self.market_days_only and not is_market_day(now):
            return False
        if self.market_hours_only and not is_market_hours(now):
            return False

        if self.run_at:
            # Run once at specific time
            if self.last_run and self.last_run.date() == now.date():
                return False  # Already ran today
            target = now.replace(hour=self.run_at.hour, minute=self.run_at.minute, second=0)
            return abs((now - target).total_seconds()) < 90  # Within 90s window

        if self.interval_minutes > 0:
            if self.last_run is None:
                return True
            elapsed = (now - self.last_run).total_seconds() / 60
            return elapsed >= self.interval_minutes

        return False

    async def execute(self):
        """Execute the task."""
        try:
            logger.info(f"[scheduler] Running: {self.name}")
            if asyncio.iscoroutinefunction(self.func):
                await self.func()
            else:
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(None, self.func)
            self.last_run = datetime.now(IST)
            self.run_count += 1
            logger.info(f"[scheduler] Completed: {self.name} (run #{self.run_count})")
        except Exception as e:
            self.errors += 1
            logger.error(f"[scheduler] Failed: {self.name}: {e}")


class MarketScheduler:
    """Manages scheduled trading tasks."""

    def __init__(self):
        self.tasks: list[ScheduledTask] = []
        self._running = False

    def add_task(self, task: ScheduledTask):
        self.tasks.append(task)

    def get_status(self) -> dict:
        now = datetime.now(IST)
        return {
            "running": self._running,
            "current_time_ist": now.strftime("%H:%M:%S"),
            "is_market_day": is_market_day(now),
            "is_market_hours": is_market_hours(now),
            "next_market_open": next_market_open().isoformat(),
            "tasks": [
                {
                    "name": t.name,
                    "interval_minutes": t.interval_minutes,
                    "run_at": t.run_at.strftime("%H:%M") if t.run_at else None,
                    "market_hours_only": t.market_hours_only,
                    "last_run": t.last_run.isoformat() if t.last_run else None,
                    "run_count": t.run_count,
                    "errors": t.errors,
                }
                for t in self.tasks
            ],
        }

    async def run_loop(self):
        """Main scheduler loop. Checks every 30 seconds."""
        self._running = True
        logger.info("[scheduler] Market scheduler started")

        while self._running:
            now = datetime.now(IST)
            for task in self.tasks:
                if task.should_run(now):
                    await task.execute()
            await asyncio.sleep(30)

    def stop(self):
        self._running = False
        logger.info("[scheduler] Market scheduler stopped")


# ── Default task functions ────────────────────────────────────────────────

def premarket_refresh():
    """Pre-market: fetch overnight data."""
    from data.ingestion.bulk_loader import bulk_load
    from config.settings import WATCHLIST
    logger.info("[premarket] Refreshing overnight data")
    bulk_load(tickers=WATCHLIST[:30], intervals=["15m", "1d"], incremental=True, delay_between_tickers=0.3)


def intraday_signal_refresh():
    """Intraday: refresh signals for top watchlist tickers."""
    from strategy.signal_generator import generate_signal_batch
    from config.settings import WATCHLIST
    logger.info("[intraday] Refreshing signals")
    generate_signal_batch(WATCHLIST[:20], interval="15m")


def intraday_check_sl_tp():
    """Check open signals for SL/TP hits."""
    from performance.tracker import update_open_signals
    resolved = update_open_signals()
    logger.info(f"[intraday] Resolved {resolved} signals")


def postmarket_report():
    """Post-market: log daily performance."""
    from performance.tracker import update_open_signals
    from config.settings import WATCHLIST
    resolved = update_open_signals()
    logger.info(f"[postmarket] Daily report: {resolved} signals resolved")


def weekly_retrain():
    """Weekly: retrain ML models."""
    now = datetime.now(IST)
    if now.weekday() != 0:  # Monday only
        return
    logger.info("[weekly] Starting full model retrain")
    try:
        from models.lstm.trainer import train as lstm_train
        from config.settings import WATCHLIST
        for ticker in WATCHLIST[:10]:
            try:
                lstm_train(ticker)
            except Exception as e:
                logger.warning(f"Retrain failed for {ticker}: {e}")
    except Exception as e:
        logger.error(f"Weekly retrain failed: {e}")


def create_default_scheduler() -> MarketScheduler:
    """Create scheduler with default trading tasks."""
    scheduler = MarketScheduler()

    scheduler.add_task(ScheduledTask(
        "Pre-market Data Refresh", premarket_refresh,
        run_at=PREMARKET_TIME, market_hours_only=False,
    ))

    scheduler.add_task(ScheduledTask(
        "Signal Refresh (15m)", intraday_signal_refresh,
        interval_minutes=15, market_hours_only=True,
    ))

    scheduler.add_task(ScheduledTask(
        "Check SL/TP", intraday_check_sl_tp,
        interval_minutes=5, market_hours_only=True,
    ))

    scheduler.add_task(ScheduledTask(
        "Post-market Report", postmarket_report,
        run_at=POSTMARKET_TIME, market_hours_only=False,
    ))

    scheduler.add_task(ScheduledTask(
        "Weekly Model Retrain", weekly_retrain,
        run_at=dtime(8, 30), market_hours_only=False,
    ))

    return scheduler
