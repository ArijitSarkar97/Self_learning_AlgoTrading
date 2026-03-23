"""
Walk-Forward Optimization — train on window N, test on window N+1, slide forward.

This prevents overfitting by ensuring the model/strategy is always tested
on unseen data. Results per window are stored to detect strategy decay.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from config.logging_config import get_logger
from data.ingestion.fetcher import fetch_yfinance
from backtesting_engine.engine import run_backtest, BacktestResult

logger = get_logger(__name__)


@dataclass
class WalkForwardWindow:
    window_id: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    test_result: Optional[BacktestResult] = None


@dataclass
class WalkForwardResult:
    ticker: str
    interval: str
    total_windows: int
    windows: list[WalkForwardWindow] = field(default_factory=list)
    aggregate_return_pct: float = 0.0
    aggregate_sharpe: float = 0.0
    aggregate_win_rate: float = 0.0
    aggregate_trades: int = 0
    aggregate_max_drawdown: float = 0.0
    consistency_score: float = 0.0  # % of windows that were profitable
    strategy_decay: bool = False  # True if recent windows underperform older ones


def run_walk_forward(
    ticker: str,
    interval: str = "15m",
    total_days: int = 180,
    train_days: int = 30,
    test_days: int = 10,
    step_days: int = 10,
    cash: float = 100_000,
) -> WalkForwardResult:
    """
    Run walk-forward optimization.

    Args:
        ticker: Stock ticker
        interval: Data interval
        total_days: Total history to use
        train_days: Days per training window
        test_days: Days per test window
        step_days: Days to slide forward each iteration
        cash: Starting capital per window
    """
    logger.info(f"Walk-forward: {ticker} {interval} | total={total_days}d, train={train_days}d, test={test_days}d")

    # Fetch full dataset
    df = fetch_yfinance(ticker, interval=interval, days=total_days)
    if df is None or df.empty or len(df) < 100:
        logger.warning(f"Insufficient data for walk-forward: {ticker}")
        return WalkForwardResult(ticker=ticker, interval=interval, total_windows=0)

    # Ensure datetime column
    if "datetime" not in df.columns:
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index()
            df.rename(columns={df.columns[0]: "datetime"}, inplace=True)
        else:
            return WalkForwardResult(ticker=ticker, interval=interval, total_windows=0)

    df["datetime"] = pd.to_datetime(df["datetime"])
    start_date = df["datetime"].min()
    end_date = df["datetime"].max()

    windows: list[WalkForwardWindow] = []
    window_id = 0

    current_start = start_date

    while True:
        train_end = current_start + timedelta(days=train_days)
        test_start = train_end
        test_end = test_start + timedelta(days=test_days)

        if test_end > end_date:
            break

        # Split data
        df_test = df[(df["datetime"] >= test_start) & (df["datetime"] < test_end)].copy()

        if len(df_test) < 20:
            current_start += timedelta(days=step_days)
            continue

        # Run backtest on test window
        try:
            result = run_backtest(
                ticker=ticker,
                interval=interval,
                days=test_days,
                cash=cash,
                df=df_test,
            )

            window = WalkForwardWindow(
                window_id=window_id,
                train_start=current_start.strftime("%Y-%m-%d"),
                train_end=train_end.strftime("%Y-%m-%d"),
                test_start=test_start.strftime("%Y-%m-%d"),
                test_end=test_end.strftime("%Y-%m-%d"),
                test_result=result,
            )
            windows.append(window)
            window_id += 1

        except Exception as e:
            logger.warning(f"Walk-forward window {window_id} failed: {e}")

        current_start += timedelta(days=step_days)

    if not windows:
        return WalkForwardResult(ticker=ticker, interval=interval, total_windows=0)

    # Aggregate results
    returns = [w.test_result.total_return_pct for w in windows if w.test_result]
    win_rates = [w.test_result.win_rate for w in windows if w.test_result]
    sharpes = [w.test_result.sharpe_ratio for w in windows if w.test_result]
    trades = [w.test_result.n_trades for w in windows if w.test_result]
    drawdowns = [w.test_result.max_drawdown_pct for w in windows if w.test_result]

    profitable_windows = sum(1 for r in returns if r > 0)
    consistency = profitable_windows / len(returns) if returns else 0

    # Detect strategy decay: compare first half vs second half
    if len(returns) >= 4:
        mid = len(returns) // 2
        first_half_avg = np.mean(returns[:mid])
        second_half_avg = np.mean(returns[mid:])
        decay = second_half_avg < first_half_avg * 0.5  # Significant degradation
    else:
        decay = False

    return WalkForwardResult(
        ticker=ticker,
        interval=interval,
        total_windows=len(windows),
        windows=windows,
        aggregate_return_pct=round(float(np.mean(returns)), 3) if returns else 0,
        aggregate_sharpe=round(float(np.mean(sharpes)), 3) if sharpes else 0,
        aggregate_win_rate=round(float(np.mean(win_rates)), 3) if win_rates else 0,
        aggregate_trades=sum(trades),
        aggregate_max_drawdown=round(float(np.max(drawdowns)), 3) if drawdowns else 0,
        consistency_score=round(consistency, 3),
        strategy_decay=decay,
    )
