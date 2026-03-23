"""
Continuous learning orchestrator using APScheduler.

Schedule (IST):
  Daily 3:45 PM  — fetch data, compute features, generate signals, update perf log
  Sunday 9:00 PM — incremental retrain all models + walk-forward backtest + evaluate
  1st Sunday/mo  — full retrain from scratch

Run: python -m learning.continuous_loop
"""

from __future__ import annotations

import traceback
from datetime import datetime

import pytz

from config.logging_config import get_logger, setup_logging
from config.settings import (
    WATCHLIST,
    COMMODITY_WATCHLIST,
    DEFAULT_INTERVAL,
    INTRADAY_LOOKBACK_DAYS,
    SCHEDULER_TIMEZONE,
    DAILY_JOB_HOUR,
    DAILY_JOB_MINUTE,
    WEEKLY_RETRAIN_DAY,
    WEEKLY_RETRAIN_HOUR,
)

ALL_WATCHLIST = WATCHLIST + COMMODITY_WATCHLIST

try:
    from config.settings import CRYPTO_WATCHLIST
    ALL_WATCHLIST = WATCHLIST + COMMODITY_WATCHLIST + CRYPTO_WATCHLIST
except ImportError:
    pass

logger = get_logger(__name__)
IST = pytz.timezone(SCHEDULER_TIMEZONE)


# ── Individual jobs ──────────────────────────────────────────────────────────

def job_fetch_and_features(tickers: list[str] = WATCHLIST, interval: str = DEFAULT_INTERVAL) -> None:
    """Daily: fetch latest data and recompute features."""
    from data.features.pipeline import run_pipeline
    logger.info("=== DAILY JOB: fetch + features [%s] ===", datetime.now(IST).isoformat())
    for ticker in tickers:
        try:
            run_pipeline(ticker, interval=interval, days=5)
            logger.info("  ✓ Data refreshed: %s", ticker)
        except Exception:
            logger.error("  ✗ fetch_features failed for %s:\n%s", ticker, traceback.format_exc())


def job_generate_signals(tickers: list[str] = WATCHLIST, interval: str = DEFAULT_INTERVAL) -> None:
    """Daily: generate signals for all watchlist tickers."""
    from strategy.signal_generator import generate_signal
    logger.info("=== DAILY JOB: signal generation ===")
    for ticker in tickers:
        try:
            result = generate_signal(ticker, interval=interval)
            logger.info(
                "  ✓ Signal %s: %s (conf=%.0f%%)",
                ticker, result.get("signal"), result.get("confidence", 0) * 100
            )
        except Exception:
            logger.error("  ✗ Signal failed for %s:\n%s", ticker, traceback.format_exc())


def job_update_performance(tickers: list[str] = WATCHLIST) -> None:
    """Daily: check open signals against current prices and log outcomes."""
    from performance.tracker import update_open_signals
    logger.info("=== DAILY JOB: performance update ===")
    for ticker in tickers:
        try:
            update_open_signals(ticker)
        except Exception:
            logger.error("  ✗ Perf update failed for %s:\n%s", ticker, traceback.format_exc())


def job_retrain(tickers: list[str] = WATCHLIST, interval: str = DEFAULT_INTERVAL, full: bool = False) -> None:
    """
    Weekly: incremental retrain for all models + backtest + evaluate.
    Monthly: full retrain from scratch.
    """
    from models.lstm import trainer as lstm_trainer
    from models.rl import trainer as rl_trainer
    from models.ensemble.classifier import train as rf_train
    from backtesting_engine.engine import run_backtest
    from learning.model_registry import register_and_evaluate

    mode = "FULL" if full else "INCREMENTAL"
    logger.info("=== WEEKLY JOB: %s RETRAIN ===", mode)

    for ticker in tickers:
        logger.info("--- Retraining %s ---", ticker)
        try:
            # ── Random Forest (fast ~30s) ────────────────────────────────
            rf_result = rf_train(ticker, interval=interval)
            bt = run_backtest(ticker, interval=interval, days=30)
            register_and_evaluate(
                ticker=ticker,
                model_type="rf",
                version=rf_result["version"],
                file_path=rf_result["file_path"],
                sharpe=bt.sharpe_ratio,
                win_rate=bt.win_rate,
                max_drawdown=bt.max_drawdown_pct / 100,
            )
            logger.info("  ✓ RF retrained v%d", rf_result["version"])
        except Exception:
            logger.error("  ✗ RF retrain failed for %s:\n%s", ticker, traceback.format_exc())

        try:
            # ── LSTM ──────────────────────────────────────────────────────
            lstm_result = lstm_trainer.train(
                ticker, interval=interval, epochs=10 if not full else 50,
                incremental=not full
            )
            bt_lstm = run_backtest(ticker, interval=interval, days=30)
            register_and_evaluate(
                ticker=ticker,
                model_type="lstm",
                version=lstm_result["version"],
                file_path=lstm_result["model_path"],
                sharpe=bt_lstm.sharpe_ratio,
                win_rate=bt_lstm.win_rate,
                max_drawdown=bt_lstm.max_drawdown_pct / 100,
            )
            logger.info("  ✓ LSTM retrained v%d", lstm_result["version"])
        except Exception:
            logger.error("  ✗ LSTM retrain failed for %s:\n%s", ticker, traceback.format_exc())

        try:
            # ── PPO RL ────────────────────────────────────────────────────
            ppo_result = rl_trainer.train(ticker, interval=interval, incremental=not full)
            bt_ppo = run_backtest(ticker, interval=interval, days=30)
            register_and_evaluate(
                ticker=ticker,
                model_type="ppo",
                version=ppo_result["version"],
                file_path=ppo_result["file_path"],
                sharpe=bt_ppo.sharpe_ratio,
                win_rate=bt_ppo.win_rate,
                max_drawdown=bt_ppo.max_drawdown_pct / 100,
            )
            logger.info("  ✓ PPO retrained v%d", ppo_result["version"])
        except Exception:
            logger.error("  ✗ PPO retrain failed for %s:\n%s", ticker, traceback.format_exc())

    logger.info("=== Retrain cycle complete ===")


def job_incremental_data(tickers: list[str] = ALL_WATCHLIST) -> None:
    """Daily: incrementally fetch and append new 5m + 1d data for all tickers."""
    from data.ingestion.bulk_loader import load_ticker
    logger.info("=== DAILY JOB: incremental data append ===")
    for ticker in tickers:
        for interval in ("1d", "5m"):
            try:
                inserted = load_ticker(ticker, interval=interval, years=10, incremental=True)
                if inserted > 0:
                    logger.info("  ✓ %s [%s]: %d new rows", ticker, interval, inserted)
            except Exception:
                logger.error("  ✗ data append failed for %s [%s]:\n%s",
                             ticker, interval, traceback.format_exc())


def daily_cycle(tickers: list[str] = WATCHLIST, interval: str = DEFAULT_INTERVAL) -> None:
    """Run the full daily pipeline manually (for testing or manual trigger)."""
    job_fetch_and_features(tickers, interval)
    job_generate_signals(tickers, interval)
    job_update_performance(tickers)


# ── Scheduler setup ─────────────────────────────────────────────────────────

def start_scheduler(tickers: list[str] = WATCHLIST) -> None:
    """Start APScheduler with all configured jobs."""
    try:
        from apscheduler.schedulers.blocking import BlockingScheduler
        from apscheduler.triggers.cron import CronTrigger
    except ImportError:
        raise ImportError("APScheduler not installed. Run: pip install APScheduler")

    scheduler = BlockingScheduler(timezone=IST)

    # Daily 3:35 PM IST — incremental data append (5m + daily for all tickers)
    scheduler.add_job(
        job_incremental_data,
        CronTrigger(
            hour=DAILY_JOB_HOUR,
            minute=max(0, DAILY_JOB_MINUTE - 10),
            day_of_week="mon-fri",
            timezone=IST,
        ),
        id="daily_data_append",
        name="Daily incremental data append (5m + 1d)",
        kwargs={"tickers": ALL_WATCHLIST},
    )

    # Daily 3:45 PM IST — fetch data + compute features
    scheduler.add_job(
        job_fetch_and_features,
        CronTrigger(
            hour=DAILY_JOB_HOUR,
            minute=DAILY_JOB_MINUTE,
            day_of_week="mon-fri",
            timezone=IST,
        ),
        id="daily_fetch",
        name="Daily data fetch + features",
        kwargs={"tickers": tickers},
    )

    # Daily 3:50 PM IST — generate signals
    scheduler.add_job(
        job_generate_signals,
        CronTrigger(
            hour=DAILY_JOB_HOUR,
            minute=DAILY_JOB_MINUTE + 5,
            day_of_week="mon-fri",
            timezone=IST,
        ),
        id="daily_signals",
        name="Daily signal generation",
        kwargs={"tickers": tickers},
    )

    # Daily 3:55 PM IST — performance update
    scheduler.add_job(
        job_update_performance,
        CronTrigger(
            hour=DAILY_JOB_HOUR,
            minute=DAILY_JOB_MINUTE + 10,
            day_of_week="mon-fri",
            timezone=IST,
        ),
        id="daily_perf",
        name="Daily performance log update",
        kwargs={"tickers": tickers},
    )

    # Weekly Sunday 9 PM IST — incremental retrain
    scheduler.add_job(
        job_retrain,
        CronTrigger(
            day_of_week=WEEKLY_RETRAIN_DAY,
            hour=WEEKLY_RETRAIN_HOUR,
            timezone=IST,
        ),
        id="weekly_retrain",
        name="Weekly incremental retrain",
        kwargs={"tickers": tickers, "full": False},
    )

    # Monthly: 1st Sunday — full retrain
    scheduler.add_job(
        job_retrain,
        CronTrigger(
            day_of_week=WEEKLY_RETRAIN_DAY,
            day="1-7",        # first week of month
            hour=WEEKLY_RETRAIN_HOUR + 1,
            timezone=IST,
        ),
        id="monthly_full_retrain",
        name="Monthly full retrain",
        kwargs={"tickers": tickers, "full": True},
    )

    logger.info("Scheduler started. Watching: %s", tickers)
    logger.info("Jobs scheduled:")
    for job in scheduler.get_jobs():
        logger.info("  • %s", job.name)

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped.")


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    setup_logging()

    parser = argparse.ArgumentParser(description="Start the continuous learning scheduler")
    parser.add_argument(
        "--tickers", nargs="+", default=WATCHLIST,
        help="Override watchlist tickers (space-separated)"
    )
    parser.add_argument(
        "--run-now", action="store_true",
        help="Run daily cycle immediately before starting scheduler"
    )
    args = parser.parse_args()

    from data.storage.database import init_db
    init_db()

    if args.run_now:
        logger.info("Running immediate daily cycle...")
        daily_cycle(args.tickers)

    start_scheduler(args.tickers)
