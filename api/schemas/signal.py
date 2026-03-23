from __future__ import annotations
from typing import Optional, Literal
from pydantic import BaseModel


class ModelSignalDetail(BaseModel):
    signal: str
    prob: Optional[float] = None
    conf: Optional[float] = None


class ModelSignals(BaseModel):
    lstm: Optional[ModelSignalDetail] = None
    rf: Optional[ModelSignalDetail] = None
    ppo: Optional[ModelSignalDetail] = None


class MethodRanking(BaseModel):
    key: str
    name: str
    score: float
    description: str


class RationaleDetail(BaseModel):
    rsi_14: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_cross: Optional[str] = None
    vwap: Optional[float] = None
    atr_14: Optional[float] = None
    bb_position: Optional[str] = None
    price_vs_vwap: Optional[str] = None
    model_signals: Optional[ModelSignals] = None
    override: Optional[str] = None
    signal_source: Optional[str] = None  # "ml_ensemble" or "technical_indicators"
    ta_method_votes: Optional[dict] = None  # which TA methods voted BUY/SELL
    recommended_method: Optional[str] = None  # best method key
    recommended_method_name: Optional[str] = None  # display name
    recommended_reason: Optional[str] = None  # human explanation
    method_rankings: Optional[list[MethodRanking]] = None  # ranked methods


class ModelVersions(BaseModel):
    lstm: Optional[int] = None
    rf: Optional[int] = None
    ppo: Optional[int] = None


class SignalResponse(BaseModel):
    signal_id: Optional[int] = None
    ticker: str
    interval: str
    signal: Literal["BUY", "SELL", "HOLD"]
    confidence: float
    entry_price: float
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    sl_pct: Optional[float] = None
    tp_pct: Optional[float] = None
    rr_ratio: Optional[float] = None
    position_size_pct: Optional[float] = None
    model_versions: Optional[ModelVersions] = None
    rationale: Optional[RationaleDetail] = None
    win_rate: Optional[float] = None
    error: Optional[str] = None


class WatchlistItem(BaseModel):
    ticker: str
    display_name: str
    exchange: str
    asset_type: Literal["equity", "commodity"]
    latest_signal: Optional[SignalResponse] = None
    live_price: Optional[float] = None
    change_pct: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    volume: Optional[int] = None
