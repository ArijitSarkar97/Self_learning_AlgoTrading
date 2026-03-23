"""
Order flow analysis engine.

Computes real-time volume delta, trade intensity, aggressor classification,
and price impact metrics from tick data.

Pipeline position: Tick Processor → Order Book → **Order Flow** → Feature Engine
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

from config.logging_config import get_logger
from data.hft import hft_config
from data.hft.tick_processor import Tick

logger = get_logger(__name__)


@dataclass(slots=True)
class Trade:
    """Classified trade record."""
    timestamp: float
    price: float
    quantity: int
    side: str          # "BUY" or "SELL"
    aggressor: bool    # True if trade was aggressive (market order)


@dataclass(slots=True)
class FlowMetrics:
    """Point-in-time order flow metrics for a symbol."""
    symbol: str
    timestamp: float

    # Volume delta
    buy_volume: int
    sell_volume: int
    net_delta: int                # buy_volume - sell_volume
    cumulative_delta: int         # Running cumulative delta

    # Trade intensity
    trade_count: int              # Trades in window
    trades_per_second: float      # Trade arrival rate
    avg_trade_size: float

    # Aggression
    aggressive_buy_ratio: float   # Fraction of aggressive buys
    aggressive_sell_ratio: float
    aggression_imbalance: float   # (agg_buy - agg_sell) / total

    # Price impact
    vwap: float                   # Volume-weighted average price
    price_impact_bps: float       # Price move per unit volume

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "timestamp": self.timestamp,
            "buy_volume": self.buy_volume,
            "sell_volume": self.sell_volume,
            "net_delta": self.net_delta,
            "cumulative_delta": self.cumulative_delta,
            "trade_count": self.trade_count,
            "trades_per_second": self.trades_per_second,
            "avg_trade_size": self.avg_trade_size,
            "aggressive_buy_ratio": self.aggressive_buy_ratio,
            "aggressive_sell_ratio": self.aggressive_sell_ratio,
            "aggression_imbalance": self.aggression_imbalance,
            "vwap": self.vwap,
            "price_impact_bps": self.price_impact_bps,
        }


class SymbolOrderFlow:
    """
    Per-symbol order flow tracker.

    Classifies trades as buy/sell using tick rule (price vs mid/previous price),
    tracks volume delta in rolling windows, and computes aggression metrics.
    """

    __slots__ = (
        "symbol", "_trades", "_window_sec", "_delta_window_sec",
        "_intensity_window_sec", "_aggression_threshold",
        "_cumulative_delta", "_last_price", "_last_mid",
        "_trade_count",
    )

    def __init__(self, symbol: str, window_sec: int = 60,
                 delta_window_sec: int = 5, intensity_window_sec: int = 10,
                 aggression_threshold: float = 0.6):
        self.symbol = symbol
        self._trades: deque[Trade] = deque(maxlen=100000)
        self._window_sec = window_sec
        self._delta_window_sec = delta_window_sec
        self._intensity_window_sec = intensity_window_sec
        self._aggression_threshold = aggression_threshold
        self._cumulative_delta = 0
        self._last_price = 0.0
        self._last_mid = 0.0
        self._trade_count = 0

    def on_tick(self, tick: Tick, trade_vol: int) -> Optional[FlowMetrics]:
        """
        Process a tick. Classifies the trade and updates flow state.
        Returns FlowMetrics if there was a trade (trade_vol > 0).
        """
        mid = tick.mid
        if mid > 0:
            self._last_mid = mid

        if trade_vol <= 0:
            self._last_price = tick.ltp
            return None

        # Classify trade direction using tick rule
        side = self._classify_trade(tick.ltp, mid)
        aggressive = self._is_aggressive(tick.ltp, mid, side)

        trade = Trade(
            timestamp=tick.timestamp,
            price=tick.ltp,
            quantity=trade_vol,
            side=side,
            aggressor=aggressive,
        )
        self._trades.append(trade)
        self._trade_count += 1

        # Update cumulative delta
        if side == "BUY":
            self._cumulative_delta += trade_vol
        else:
            self._cumulative_delta -= trade_vol

        self._last_price = tick.ltp

        return self._compute_metrics(tick.timestamp)

    def _classify_trade(self, price: float, mid: float) -> str:
        """
        Classify trade as BUY or SELL using tick rule:
        - Price >= ask (or above mid) → BUY (buyer aggressor)
        - Price <= bid (or below mid) → SELL (seller aggressor)
        - Otherwise use last price comparison
        """
        if mid > 0:
            if price > mid:
                return "BUY"
            elif price < mid:
                return "SELL"

        # Tick rule fallback: compare to last price
        if self._last_price > 0:
            if price > self._last_price:
                return "BUY"
            elif price < self._last_price:
                return "SELL"

        return "BUY"  # Default to buy if unable to classify

    def _is_aggressive(self, price: float, mid: float, side: str) -> bool:
        """Determine if the trade was aggressive (crossing the spread)."""
        if mid <= 0:
            return False
        if side == "BUY" and price >= mid:
            return True
        if side == "SELL" and price <= mid:
            return True
        return False

    def _compute_metrics(self, now: float) -> FlowMetrics:
        """Compute flow metrics over the configured windows."""
        # Get trades in the main window
        cutoff = now - self._window_sec
        window_trades = [t for t in self._trades if t.timestamp >= cutoff]

        # Volume delta
        buy_vol = sum(t.quantity for t in window_trades if t.side == "BUY")
        sell_vol = sum(t.quantity for t in window_trades if t.side == "SELL")

        # Trade intensity (short window)
        intensity_cutoff = now - self._intensity_window_sec
        intensity_trades = [t for t in window_trades if t.timestamp >= intensity_cutoff]
        tps = len(intensity_trades) / max(self._intensity_window_sec, 0.001)

        # Average trade size
        total_trades = len(window_trades)
        avg_size = (buy_vol + sell_vol) / max(total_trades, 1)

        # Aggression metrics
        agg_buys = sum(1 for t in window_trades if t.side == "BUY" and t.aggressor)
        agg_sells = sum(1 for t in window_trades if t.side == "SELL" and t.aggressor)
        total_agg = agg_buys + agg_sells

        agg_buy_ratio = agg_buys / max(total_trades, 1)
        agg_sell_ratio = agg_sells / max(total_trades, 1)
        agg_imbalance = (agg_buys - agg_sells) / max(total_agg, 1)

        # VWAP
        total_vol = buy_vol + sell_vol
        vwap = (
            sum(t.price * t.quantity for t in window_trades) / total_vol
            if total_vol > 0 else 0.0
        )

        # Price impact: price change per unit volume (in bps)
        if len(window_trades) >= 2 and total_vol > 0 and window_trades[0].price > 0:
            price_change = window_trades[-1].price - window_trades[0].price
            impact = (price_change / window_trades[0].price) * 10000 / (total_vol / 1000)
        else:
            impact = 0.0

        return FlowMetrics(
            symbol=self.symbol,
            timestamp=now,
            buy_volume=buy_vol,
            sell_volume=sell_vol,
            net_delta=buy_vol - sell_vol,
            cumulative_delta=self._cumulative_delta,
            trade_count=total_trades,
            trades_per_second=tps,
            avg_trade_size=avg_size,
            aggressive_buy_ratio=agg_buy_ratio,
            aggressive_sell_ratio=agg_sell_ratio,
            aggression_imbalance=agg_imbalance,
            vwap=vwap,
            price_impact_bps=impact,
        )

    def get_short_delta(self, now: float) -> int:
        """Get net volume delta over the short (delta) window."""
        cutoff = now - self._delta_window_sec
        buy = sum(t.quantity for t in self._trades if t.timestamp >= cutoff and t.side == "BUY")
        sell = sum(t.quantity for t in self._trades if t.timestamp >= cutoff and t.side == "SELL")
        return buy - sell

    @property
    def cumulative_delta(self) -> int:
        return self._cumulative_delta

    @property
    def total_trades(self) -> int:
        return self._trade_count


class OrderFlowEngine:
    """
    Central order flow engine — manages per-symbol flow trackers.

    Register as a TickProcessor callback:
        tick_processor.register_callback(flow_engine.on_tick)
    """

    def __init__(self):
        cfg = hft_config.load_config()
        flow_cfg = cfg.get("order_flow", {})

        self._window_sec = flow_cfg.get("window_sec", 60)
        self._delta_window_sec = flow_cfg.get("delta_window_sec", 5)
        self._intensity_window_sec = flow_cfg.get("intensity_window_sec", 10)
        self._aggression_threshold = flow_cfg.get("aggression_threshold", 0.6)

        self._flows: dict[str, SymbolOrderFlow] = {}
        self._callbacks: list = []

    def _get_flow(self, symbol: str) -> SymbolOrderFlow:
        if symbol not in self._flows:
            self._flows[symbol] = SymbolOrderFlow(
                symbol=symbol,
                window_sec=self._window_sec,
                delta_window_sec=self._delta_window_sec,
                intensity_window_sec=self._intensity_window_sec,
                aggression_threshold=self._aggression_threshold,
            )
        return self._flows[symbol]

    def on_tick(self, tick: Tick, trade_vol: int) -> Optional[FlowMetrics]:
        """TickProcessor callback — processes tick and returns flow metrics."""
        flow = self._get_flow(tick.symbol)
        metrics = flow.on_tick(tick, trade_vol)

        if metrics:
            for cb in self._callbacks:
                try:
                    cb(metrics)
                except Exception as exc:
                    logger.error("Flow callback error: %s", exc)

        return metrics

    def register_callback(self, fn) -> None:
        self._callbacks.append(fn)

    def get_metrics(self, symbol: str) -> Optional[FlowMetrics]:
        flow = self._flows.get(symbol)
        if not flow:
            return None
        now = time.time()
        return flow._compute_metrics(now)

    def get_delta(self, symbol: str) -> int:
        flow = self._flows.get(symbol)
        return flow.cumulative_delta if flow else 0

    @property
    def stats(self) -> dict:
        return {
            "symbols": len(self._flows),
            "flows": {
                s: {"trades": f.total_trades, "cum_delta": f.cumulative_delta}
                for s, f in self._flows.items()
            },
        }
