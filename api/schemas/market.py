from __future__ import annotations
from typing import Optional
from pydantic import BaseModel


class HistoryBar(BaseModel):
    time: int        # Unix timestamp seconds (required by Lightweight Charts)
    open: float
    high: float
    low: float
    close: float
    volume: int


class QuoteData(BaseModel):
    ticker: str
    ltp: float
    change_pct: float
    high: float
    low: float
    volume: int
    open: float


class BacktestResponse(BaseModel):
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
