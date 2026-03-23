"""
Automatic daily data update scheduler.

Schedule (IST):
    Mon-Fri 3:40 PM  — Incremental update for all symbols (5m + 15m + 1h + 1d)
    Saturday 10 AM   — Weekend full sync (fill any gaps from the week)

Run:
    python -m data.warehouse.scheduler
    python -m data.warehouse.scheduler --run-now
"""

from __future__ import annotations

import traceback
from datetime import datetime

import pytz

from config.logging_config import get_logger, setup_logging
from data.warehouse.warehouse_config import load_config, get_all_symbols, get_timeframes

logger = get_logger(__name__)


def job_daily_update():
    """Daily incremental data update for all symbols and timeframes."""
    from data.warehouse.data_loader import update_data

    cfg = load_config()
    symbols = get_all_symbols()
    timeframes = get_timeframes()
    tz = pytz.timezone(cfg.get("scheduler", {}).get("timezone", "Asia/Kolkata"))

    logger.info("=" * 60)
    logger.info("DAILY UPDATE started at %s", datetime.now(tz).isoformat())
    logger.info("Symbols: %d | Timeframes: %s", len(symbols), timeframes)
    logger.info("=" * 60)

    success = 0
    failed = 0

    for symbol in symbols:
        for tf in timeframes:
            try:
                df = update_data(symbol, tf)
                if not df.empty:
                    success += 1
                else:
                    failed += 1
            except Exception:
                failed += 1
                logger.error("Update failed %s [%s]:\n%s", symbol, tf, traceback.format_exc())

    logger.info("=" * 60)
    logger.info("DAILY UPDATE complete: %d success, %d failed", success, failed)
    logger.info("=" * 60)


def job_weekend_sync():
    """Weekend full sync — fill gaps and ensure data integrity."""
    from data.warehouse.data_loader import sync_all
    from data.warehouse.csv_loader import import_all_csv

    cfg = load_config()
    tz = pytz.timezone(cfg.get("scheduler", {}).get("timezone", "Asia/Kolkata"))

    logger.info("WEEKEND SYNC started at %s", datetime.now(tz).isoformat())

    # Import any new CSV files
    try:
        import_all_csv()
    except Exception:
        logger.error("CSV import failed:\n%s", traceback.format_exc())

    # Full sync
    sync_all(delay=1.5)


def start_scheduler():
    """Start the APScheduler with daily and weekend jobs."""
    try:
        from apscheduler.schedulers.blocking import BlockingScheduler
        from apscheduler.triggers.cron import CronTrigger
    except ImportError:
        raise ImportError("APScheduler not installed. Run: pip install APScheduler")

    cfg = load_config()
    sched_cfg = cfg.get("scheduler", {})
    tz = pytz.timezone(sched_cfg.get("timezone", "Asia/Kolkata"))

    scheduler = BlockingScheduler(timezone=tz)

    # Daily update: Mon-Fri at configured time
    hour = sched_cfg.get("daily_update_hour", 15)
    minute = sched_cfg.get("daily_update_minute", 40)

    scheduler.add_job(
        job_daily_update,
        CronTrigger(hour=hour, minute=minute, day_of_week="mon-fri", timezone=tz),
        id="warehouse_daily_update",
        name=f"Daily data update ({hour}:{minute:02d} IST)",
    )

    # Weekend sync: Saturday morning
    if sched_cfg.get("weekend_full_sync", True):
        wk_hour = sched_cfg.get("weekend_sync_hour", 10)
        scheduler.add_job(
            job_weekend_sync,
            CronTrigger(hour=wk_hour, day_of_week="sat", timezone=tz),
            id="warehouse_weekend_sync",
            name=f"Weekend full sync (Sat {wk_hour}:00 IST)",
        )

    logger.info("Warehouse scheduler started:")
    for job in scheduler.get_jobs():
        logger.info("  %s", job.name)

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Warehouse scheduler stopped.")


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    setup_logging("INFO")

    parser = argparse.ArgumentParser(description="Data Warehouse Scheduler")
    parser.add_argument("--run-now", action="store_true", help="Run daily update immediately")
    parser.add_argument("--sync", action="store_true", help="Run full sync immediately")
    args = parser.parse_args()

    if args.run_now:
        logger.info("Running immediate daily update...")
        job_daily_update()
    elif args.sync:
        logger.info("Running immediate full sync...")
        job_weekend_sync()
    else:
        start_scheduler()
