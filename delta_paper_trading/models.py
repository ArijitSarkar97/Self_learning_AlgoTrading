"""Core data models — zero external deps, pure dataclasses."""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import time
import uuid


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


class SignalType(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"


class TradeStatus(str, Enum):
    OPEN = "OPEN"
    WIN = "WIN"
    LOSS = "LOSS"
    TRAILING = "TRAILING"
    MANUAL_CLOSE = "MANUAL_CLOSE"


# ── Tick ────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class Tick:
    symbol: str
    price: float
    size: float
    side: Side
    timestamp: float  # unix seconds


# ── Candle ──────────────────────────────────────────────────────────────────


@dataclass
class Candle:
    symbol: str
    timeframe: int  # minutes
    timestamp: float  # candle open time
    open: float
    high: float
    low: float
    close: float
    volume: float
    trades: int = 0
    vwap: float = 0.0
    complete: bool = False

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "timestamp": self.timestamp,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "trades": self.trades,
            "vwap": self.vwap,
            "complete": self.complete,
        }


# ── Order Book ──────────────────────────────────────────────────────────────


@dataclass(slots=True)
class OrderBookLevel:
    price: float
    size: float


@dataclass
class OrderBook:
    symbol: str
    bids: list[OrderBookLevel] = field(default_factory=list)
    asks: list[OrderBookLevel] = field(default_factory=list)
    timestamp: float = 0.0

    @property
    def best_bid(self) -> float:
        return self.bids[0].price if self.bids else 0.0

    @property
    def best_ask(self) -> float:
        return self.asks[0].price if self.asks else 0.0

    @property
    def mid_price(self) -> float:
        bb, ba = self.best_bid, self.best_ask
        return (bb + ba) / 2 if bb and ba else bb or ba

    @property
    def spread(self) -> float:
        return self.best_ask - self.best_bid if self.best_ask and self.best_bid else 0.0

    @property
    def spread_bps(self) -> float:
        mid = self.mid_price
        return (self.spread / mid * 10_000) if mid > 0 else 0.0

    @property
    def imbalance(self) -> float:
        bid_vol = sum(l.size for l in self.bids[:5])
        ask_vol = sum(l.size for l in self.asks[:5])
        total = bid_vol + ask_vol
        return (bid_vol - ask_vol) / total if total > 0 else 0.0

    @property
    def bid_depth(self) -> float:
        return sum(l.size for l in self.bids[:10])

    @property
    def ask_depth(self) -> float:
        return sum(l.size for l in self.asks[:10])

    @property
    def depth_ratio(self) -> float:
        ad = self.ask_depth
        return self.bid_depth / ad if ad > 0 else 1.0


# ── Features ────────────────────────────────────────────────────────────────


@dataclass
class Features:
    symbol: str
    timestamp: float = 0.0
    price: float = 0.0
    ema_fast: float = 0.0
    ema_slow: float = 0.0
    rsi: float = 50.0
    vwap: float = 0.0
    atr: float = 0.0
    volume_ma: float = 0.0
    volume_spike: bool = False
    ob_imbalance: float = 0.0
    ob_spread_bps: float = 0.0
    depth_ratio: float = 1.0
    trade_velocity: float = 0.0

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "timestamp": self.timestamp,
            "price": self.price,
            "ema_fast": round(self.ema_fast, 2),
            "ema_slow": round(self.ema_slow, 2),
            "rsi": round(self.rsi, 2),
            "vwap": round(self.vwap, 2),
            "atr": round(self.atr, 4),
            "volume_ma": round(self.volume_ma, 4),
            "volume_spike": self.volume_spike,
            "ob_imbalance": round(self.ob_imbalance, 4),
            "ob_spread_bps": round(self.ob_spread_bps, 2),
            "depth_ratio": round(self.depth_ratio, 4),
            "trade_velocity": round(self.trade_velocity, 2),
        }


# ── Signal ──────────────────────────────────────────────────────────────────


@dataclass
class Signal:
    symbol: str
    type: SignalType
    price: float
    confidence: float
    timestamp: float
    features: Optional[Features] = None
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "type": self.type.value,
            "price": self.price,
            "confidence": round(self.confidence, 4),
            "timestamp": self.timestamp,
            "reason": self.reason,
        }


# ── Paper Trade ─────────────────────────────────────────────────────────────


@dataclass
class PaperTrade:
    symbol: str
    side: Side
    entry_price: float
    quantity: float
    stop_loss: float
    take_profit: float
    trailing_stop: float
    entry_time: float
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: TradeStatus = TradeStatus.OPEN
    current_price: float = 0.0
    exit_price: float = 0.0
    exit_time: float = 0.0
    pnl: float = 0.0
    pnl_pct: float = 0.0
    fees: float = 0.0
    signal_reason: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "symbol": self.symbol,
            "side": self.side.value,
            "entry_price": self.entry_price,
            "quantity": self.quantity,
            "stop_loss": round(self.stop_loss, 2),
            "take_profit": round(self.take_profit, 2),
            "trailing_stop": round(self.trailing_stop, 2),
            "entry_time": self.entry_time,
            "status": self.status.value,
            "current_price": self.current_price,
            "exit_price": self.exit_price,
            "exit_time": self.exit_time,
            "pnl": round(self.pnl, 2),
            "pnl_pct": round(self.pnl_pct, 4),
            "fees": round(self.fees, 4),
            "signal_reason": self.signal_reason,
        }


# ── Portfolio Snapshot ──────────────────────────────────────────────────────


@dataclass
class PortfolioSnapshot:
    timestamp: float
    capital: float
    available: float
    unrealized_pnl: float
    realized_pnl: float
    open_trades: int
    closed_trades: int
    win_rate: float
    sharpe: float
    max_drawdown_pct: float
    daily_pnl: float
    daily_trades: int
