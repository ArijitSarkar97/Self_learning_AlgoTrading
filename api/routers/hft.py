"""
HFT pipeline API endpoints.

Provides real-time microstructure data, order flow metrics,
signal history, and pipeline control.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Query
from pydantic import BaseModel

from config.logging_config import get_logger

logger = get_logger(__name__)

router = APIRouter()

# ── Singleton pipeline instance ─────────────────────────────────────────

_pipeline = None


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        from data.hft.pipeline import HFTPipeline
        _pipeline = HFTPipeline()
    return _pipeline


# ── Response models ─────────────────────────────────────────────────────

class HFTStatsResponse(BaseModel):
    total_ticks: int = 0
    parse_errors: int = 0
    out_of_order: int = 0
    symbols: int = 0
    buffer_sizes: dict = {}
    order_book_symbols: int = 0
    order_flow_symbols: int = 0
    feature_symbols: int = 0
    total_signals: int = 0
    storage_written: int = 0
    storage_buffered: int = 0
    is_live: bool = False


class OrderBookLevel(BaseModel):
    price: float
    quantity: int
    orders: int = 0


class OrderBookResponse(BaseModel):
    symbol: str
    mid_price: float = 0
    spread: float = 0
    spread_bps: float = 0
    imbalance: float = 0
    weighted_mid: float = 0
    bid_depth: int = 0
    ask_depth: int = 0
    best_bid: float = 0
    best_ask: float = 0
    best_bid_qty: int = 0
    best_ask_qty: int = 0
    levels: int = 0
    bids: list[OrderBookLevel] = []
    asks: list[OrderBookLevel] = []


class OrderFlowResponse(BaseModel):
    symbol: str
    buy_volume: int = 0
    sell_volume: int = 0
    net_delta: int = 0
    cumulative_delta: int = 0
    trade_count: int = 0
    trades_per_second: float = 0
    avg_trade_size: float = 0
    aggressive_buy_ratio: float = 0
    aggressive_sell_ratio: float = 0
    aggression_imbalance: float = 0
    vwap: float = 0
    price_impact_bps: float = 0


class MicroFeaturesResponse(BaseModel):
    symbol: str
    timestamp: float = 0

    spread_bps: float = 0
    spread_z_score: float = 0

    imbalance_l1: float = 0
    imbalance_l3: float = 0
    imbalance_l5: float = 0
    weighted_imbalance: float = 0

    bid_depth: int = 0
    ask_depth: int = 0
    depth_ratio: float = 0
    liquidity_score: float = 0

    mid_price: float = 0
    price_velocity: float = 0
    price_volatility: float = 0

    trade_intensity: float = 0
    net_delta: int = 0
    cumulative_delta: int = 0
    vwap_deviation_bps: float = 0
    volume_spike: float = 0

    ema_imbalance: float = 0
    ema_spread: float = 0
    ema_intensity: float = 0


class HFTSignalItem(BaseModel):
    symbol: str
    timestamp: float
    side: str
    confidence: float
    reason: str
    signal_type: str
    mid_price: float
    spread_bps: float
    imbalance: float
    net_delta: int
    trade_intensity: float
    price_velocity: float


class HFTSymbolSummary(BaseModel):
    symbol: str
    ltp: float = 0
    mid_price: float = 0
    spread_bps: float = 0
    imbalance: float = 0
    net_delta: int = 0
    cumulative_delta: int = 0
    trade_intensity: float = 0
    price_velocity: float = 0
    volume_spike: float = 0
    tick_count: int = 0
    signal_count: int = 0
    last_signal: Optional[HFTSignalItem] = None


# ── Endpoints ───────────────────────────────────────────────────────────

@router.get("/hft/stats", response_model=HFTStatsResponse)
async def hft_stats():
    """Get overall HFT pipeline statistics."""
    p = _get_pipeline()
    s = p.stats

    tp = s.get("tick_processor", {})
    ob = s.get("order_book", {})
    of = s.get("order_flow", {})
    fe = s.get("features", {})
    sig = s.get("signals", {})
    st = s.get("storage", {})

    return HFTStatsResponse(
        total_ticks=tp.get("total_ticks", 0),
        parse_errors=tp.get("parse_errors", 0),
        out_of_order=tp.get("out_of_order", 0),
        symbols=tp.get("symbols", 0),
        buffer_sizes=tp.get("buffer_sizes", {}),
        order_book_symbols=ob.get("symbols", 0),
        order_flow_symbols=of.get("symbols", 0),
        feature_symbols=fe.get("symbols", 0),
        total_signals=sig.get("total_signals", 0),
        storage_written=st.get("total_written", 0),
        storage_buffered=st.get("buffered_ticks", 0),
        is_live=hasattr(p, '_market_stream') and p._market_stream is not None and getattr(p._market_stream, 'is_running', False),
    )


@router.get("/hft/symbols")
async def hft_symbols():
    """Get list of HFT-tracked symbols with summary data."""
    p = _get_pipeline()
    summaries = []

    for symbol in p.tick_processor.symbols:
        buf = p.tick_processor.get_buffer(symbol)
        latest_tick = buf.latest

        # Get features
        feat = p.feature_engine.get_features(symbol)

        # Get signals
        signals = p.signal_engine.get_signals_for_symbol(symbol, n=1)
        last_sig = None
        if signals:
            s = signals[-1]
            last_sig = HFTSignalItem(
                symbol=s.symbol, timestamp=s.timestamp, side=s.side,
                confidence=s.confidence, reason=s.reason, signal_type=s.signal_type,
                mid_price=s.mid_price, spread_bps=s.spread_bps, imbalance=s.imbalance,
                net_delta=s.net_delta, trade_intensity=s.trade_intensity,
                price_velocity=s.price_velocity,
            )

        summaries.append(HFTSymbolSummary(
            symbol=symbol,
            ltp=latest_tick.ltp if latest_tick else 0,
            mid_price=feat.mid_price if feat else 0,
            spread_bps=feat.spread_bps if feat else 0,
            imbalance=feat.weighted_imbalance if feat else 0,
            net_delta=feat.net_delta if feat else 0,
            cumulative_delta=feat.cumulative_delta if feat else 0,
            trade_intensity=feat.trade_intensity if feat else 0,
            price_velocity=feat.price_velocity if feat else 0,
            volume_spike=feat.volume_spike if feat else 0,
            tick_count=buf.total_ticks,
            signal_count=len(p.signal_engine.get_signals_for_symbol(symbol)),
            last_signal=last_sig,
        ))

    return summaries


@router.get("/hft/orderbook/{symbol}", response_model=OrderBookResponse)
async def hft_orderbook(symbol: str):
    """Get current order book for a symbol."""
    p = _get_pipeline()
    book = p.order_book._books.get(symbol)

    if not book or not book.latest:
        return OrderBookResponse(symbol=symbol)

    snap = book.latest
    return OrderBookResponse(
        symbol=symbol,
        mid_price=snap.mid_price,
        spread=snap.spread,
        spread_bps=snap.spread_bps,
        imbalance=snap.imbalance,
        weighted_mid=snap.weighted_mid,
        bid_depth=snap.bid_depth,
        ask_depth=snap.ask_depth,
        best_bid=snap.bids[0].price if snap.bids else 0,
        best_ask=snap.asks[0].price if snap.asks else 0,
        best_bid_qty=snap.bids[0].quantity if snap.bids else 0,
        best_ask_qty=snap.asks[0].quantity if snap.asks else 0,
        levels=len(snap.bids),
        bids=[OrderBookLevel(price=l.price, quantity=l.quantity, orders=l.orders) for l in snap.bids],
        asks=[OrderBookLevel(price=l.price, quantity=l.quantity, orders=l.orders) for l in snap.asks],
    )


@router.get("/hft/flow/{symbol}", response_model=OrderFlowResponse)
async def hft_flow(symbol: str):
    """Get order flow metrics for a symbol."""
    p = _get_pipeline()
    metrics = p.order_flow.get_metrics(symbol)

    if not metrics:
        return OrderFlowResponse(symbol=symbol)

    return OrderFlowResponse(**metrics.to_dict())


@router.get("/hft/features/{symbol}", response_model=MicroFeaturesResponse)
async def hft_features(symbol: str):
    """Get microstructure features for a symbol."""
    p = _get_pipeline()
    feat = p.feature_engine.get_features(symbol)

    if not feat:
        return MicroFeaturesResponse(symbol=symbol)

    return MicroFeaturesResponse(
        symbol=feat.symbol, timestamp=feat.timestamp,
        spread_bps=feat.spread_bps, spread_z_score=feat.spread_z_score,
        imbalance_l1=feat.imbalance_l1, imbalance_l3=feat.imbalance_l3,
        imbalance_l5=feat.imbalance_l5, weighted_imbalance=feat.weighted_imbalance,
        bid_depth=feat.bid_depth, ask_depth=feat.ask_depth,
        depth_ratio=feat.depth_ratio, liquidity_score=feat.liquidity_score,
        mid_price=feat.mid_price, price_velocity=feat.price_velocity,
        price_volatility=feat.price_volatility,
        trade_intensity=feat.trade_intensity, net_delta=feat.net_delta,
        cumulative_delta=feat.cumulative_delta, vwap_deviation_bps=feat.vwap_deviation_bps,
        volume_spike=feat.volume_spike,
        ema_imbalance=feat.ema_imbalance, ema_spread=feat.ema_spread,
        ema_intensity=feat.ema_intensity,
    )


@router.get("/hft/signals", response_model=list[HFTSignalItem])
async def hft_signals(
    symbol: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=500),
):
    """Get recent HFT signals, optionally filtered by symbol."""
    p = _get_pipeline()

    if symbol:
        signals = p.signal_engine.get_signals_for_symbol(symbol, n=limit)
    else:
        signals = p.signal_engine.get_recent_signals(n=limit)

    return [
        HFTSignalItem(
            symbol=s.symbol, timestamp=s.timestamp, side=s.side,
            confidence=s.confidence, reason=s.reason, signal_type=s.signal_type,
            mid_price=s.mid_price, spread_bps=s.spread_bps, imbalance=s.imbalance,
            net_delta=s.net_delta, trade_intensity=s.trade_intensity,
            price_velocity=s.price_velocity,
        )
        for s in signals
    ]


@router.get("/hft/config")
async def hft_config_endpoint():
    """Get HFT configuration."""
    from data.hft import hft_config as hcfg
    cfg = hcfg.load_config()
    return {
        "symbols": hcfg.get_symbols(),
        "stream": cfg.get("stream", {}),
        "tick_buffer": cfg.get("tick_buffer", {}),
        "order_book": cfg.get("order_book", {}),
        "order_flow": cfg.get("order_flow", {}),
        "features": cfg.get("features", {}),
        "signals": cfg.get("signals", {}),
    }


@router.post("/hft/simulate")
async def hft_simulate(
    symbol: str = Query("NSE:RELIANCE-EQ"),
    ticks: int = Query(200, ge=10, le=5000),
    trend: float = Query(0.1, ge=-5, le=5),
    base_price: float = Query(2450.0),
):
    """
    Run a simulated tick stream through the pipeline for demo/testing.
    Returns pipeline stats and any signals generated.
    """
    import time as _time
    import random

    p = _get_pipeline()
    signals_fired = []
    p.signal_engine.register_callback(lambda s: signals_fired.append(s))

    price = base_price
    volume = 1_000_000

    for i in range(ticks):
        noise = random.gauss(0, 0.3)
        price += trend + noise
        price = max(price, 1.0)
        volume += random.randint(100, 10000)

        bid_skew = random.uniform(-0.3, 0.3)
        msg = {
            "symbol": symbol,
            "ltp": round(price, 2),
            "vol_traded_today": volume,
            "bid_price": round(price - 0.25, 2),
            "ask_price": round(price + 0.25, 2),
            "bid_size": int(500 + bid_skew * 1000 + random.randint(0, 200)),
            "ask_size": int(500 - bid_skew * 1000 + random.randint(0, 200)),
            "last_traded_qty": random.randint(10, 200),
            "exch_feed_time": _time.time() - 0.001,
            "open_price": base_price,
            "high_price": max(base_price + 20, price),
            "low_price": min(base_price - 20, price),
            "prev_close_price": base_price - 5,
            "chp": ((price - base_price) / base_price) * 100,
        }
        p.tick_processor.process_message(msg)

    return {
        "ticks_processed": ticks,
        "symbol": symbol,
        "signals": [
            {
                "side": s.side, "confidence": round(s.confidence, 3),
                "type": s.signal_type, "reason": s.reason,
                "price": round(s.mid_price, 2),
            }
            for s in signals_fired
        ],
        "stats": p.stats,
    }
