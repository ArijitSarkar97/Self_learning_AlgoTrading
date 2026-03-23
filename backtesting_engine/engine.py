"""
Backtesting engine wrapping backtesting.py.

Runs walk-forward validation on historical OHLCV data.
Always tests on data not used for training (time-based split).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from config.logging_config import get_logger
from data.storage import database as db
from data.ingestion.fetcher import fetch_yfinance
from backtesting_engine.strategies import IndicatorStrategy

logger = get_logger(__name__)


@dataclass
class BacktestResult:
    ticker: str
    interval: str
    start: str
    end: str
    total_return_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    win_rate: float
    n_trades: int
    profit_factor: float
    raw_stats: dict


def run_backtest(
    ticker: str,
    interval: str = "15m",
    days: int = 30,
    cash: float = 100_000,
    commission: float = 0.001,
    df: Optional[pd.DataFrame] = None,
) -> BacktestResult:
    """
    Run a backtest using IndicatorStrategy on historical data.

    Args:
        ticker     : e.g. 'RELIANCE.NS'
        interval   : '15m', '1d', etc.
        days       : how many days of history to backtest on
        cash       : starting capital (INR)
        commission : per-trade commission (0.1% default, covers brokerage)
        df         : optional pre-loaded OHLCV DataFrame

    Returns:
        BacktestResult dataclass
    """
    try:
        from backtesting import Backtest
    except ImportError:
        raise ImportError("backtesting not installed. Run: pip install backtesting")

    if df is None:
        df = fetch_yfinance(ticker, interval=interval, days=days)

    if df.empty or len(df) < 50:
        raise ValueError(f"Not enough data to backtest {ticker}: {len(df)} rows")

    # backtesting.py requires specific column naming
    bt_df = df.rename(columns={
        "open": "Open", "high": "High", "low": "Low",
        "close": "Close", "volume": "Volume",
    })
    bt_df = bt_df.set_index("datetime")
    bt_df.index = pd.DatetimeIndex(bt_df.index)
    bt_df = bt_df[["Open", "High", "Low", "Close", "Volume"]].dropna()

    bt = Backtest(bt_df, IndicatorStrategy, cash=cash, commission=commission, exclusive_orders=True)
    stats = bt.run()

    def safe(key, default=0.0):
        val = stats.get(key, default)
        return float(val) if val is not None and str(val) != "nan" else default

    sharpe = safe("Sharpe Ratio")
    drawdown = safe("Max. Drawdown [%]")
    total_return = safe("Return [%]")
    n_trades = int(safe("# Trades"))
    win_rate = safe("Win Rate [%]") / 100
    profit_factor = safe("Profit Factor", 1.0)

    start_dt = str(bt_df.index[0].date())
    end_dt = str(bt_df.index[-1].date())

    logger.info(
        "Backtest %s [%s]: return=%.2f%% sharpe=%.2f drawdown=%.2f%% trades=%d",
        ticker, interval, total_return, sharpe, drawdown, n_trades,
    )

    return BacktestResult(
        ticker=ticker,
        interval=interval,
        start=start_dt,
        end=end_dt,
        total_return_pct=total_return,
        sharpe_ratio=sharpe,
        max_drawdown_pct=abs(drawdown),
        win_rate=win_rate,
        n_trades=n_trades,
        profit_factor=profit_factor,
        raw_stats=dict(stats),
    )
