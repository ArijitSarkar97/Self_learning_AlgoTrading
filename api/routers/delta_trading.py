"""
FastAPI router for Delta Exchange Paper Trading System.
Exposes endpoints for the frontend to monitor and control the system.
Auto-starts the WebSocket connection on first status request.
"""

from __future__ import annotations
import asyncio
import logging
from typing import Optional

from fastapi import APIRouter, Query

logger = logging.getLogger("delta.api")
router = APIRouter(tags=["delta-trading"])

# Global system instance — initialized on first access
_system = None
_system_task = None


def _get_system():
    """Lazy-load system to avoid import-time side effects."""
    global _system
    if _system is None:
        from delta_paper_trading.config import load_settings
        from delta_paper_trading.main import DeltaTradingSystem

        cfg = load_settings()
        # Don't call setup_logging() — uvicorn manages its own logging
        _system = DeltaTradingSystem(cfg)
    return _system


async def _ensure_running():
    """Auto-start the Delta system if it's not running."""
    global _system_task
    system = _get_system()
    if _system_task and not _system_task.done():
        return system  # Already running
    _system_task = asyncio.create_task(system.start())
    logger.info("Delta system auto-started for symbols: %s", system.cfg.symbols)
    return system


@router.post("/delta/start")
async def start_system():
    """Start the Delta paper trading system."""
    system = await _ensure_running()
    return {"status": "started", "symbols": system.cfg.symbols}


@router.post("/delta/stop")
async def stop_system():
    """Stop the Delta paper trading system."""
    global _system_task
    system = _get_system()
    await system.stop()

    if _system_task:
        _system_task.cancel()
        _system_task = None

    return {"status": "stopped"}


@router.get("/delta/status")
async def get_status():
    """Get full system status. Auto-starts the system on first call."""
    try:
        await _ensure_running()
        system = _get_system()
        return system.get_status()
    except Exception as e:
        logger.exception("Error in delta status endpoint")
        return {"error": str(e), "type": type(e).__name__}


@router.get("/delta/portfolio")
async def get_portfolio():
    """Get portfolio state with trades and metrics."""
    system = _get_system()
    return system.trader.to_dict()


@router.get("/delta/prices")
async def get_prices():
    """Get latest prices for all symbols."""
    system = _get_system()
    return {"prices": dict(system._prices)}


@router.get("/delta/orderbook/{symbol}")
async def get_orderbook(symbol: str):
    """Get current order book for a symbol."""
    system = _get_system()
    return system.orderbook.get_metrics(symbol)


@router.get("/delta/features/{symbol}")
async def get_features(symbol: str):
    """Get computed features for a symbol."""
    system = _get_system()
    feat = system.features.get_features(symbol)
    return feat.to_dict() if feat else {"error": "No features available"}


@router.get("/delta/signals")
async def get_signals():
    """Get last signal for each symbol."""
    system = _get_system()
    return {
        sym: system.strategy.get_last_signal(sym).to_dict()
        for sym in system.cfg.symbols
        if system.strategy.get_last_signal(sym)
    }


@router.get("/delta/candles/{symbol}")
async def get_candles(
    symbol: str,
    timeframe: int = Query(1, description="Timeframe in minutes"),
    limit: int = Query(100, description="Max candles to return"),
):
    """Get candle history for a symbol."""
    system = _get_system()
    candles = system.candles.get_candles(symbol, timeframe, limit)
    return [c.to_dict() for c in candles]


@router.get("/delta/trades")
async def get_trades(status: str = Query("all", description="Filter: open, closed, all")):
    """Get trade history."""
    system = _get_system()
    if status == "open":
        return [t.to_dict() for t in system.trader.open_trades]
    elif status == "closed":
        return [t.to_dict() for t in system.trader.closed_trades]
    return {
        "open": [t.to_dict() for t in system.trader.open_trades],
        "closed": [t.to_dict() for t in system.trader.closed_trades],
    }


@router.post("/delta/close/{symbol}")
async def close_position(symbol: str):
    """Manually close a position."""
    system = _get_system()
    price = system._prices.get(symbol)
    trade = system.trader.close_position(symbol, price)
    if trade:
        return {"status": "closed", "trade": trade.to_dict()}
    return {"error": f"No open position for {symbol}"}


@router.get("/delta/equity-curve")
async def get_equity_curve():
    """Get equity curve data points."""
    system = _get_system()
    return [{"time": t, "equity": e} for t, e in system.trader.equity_curve]


@router.get("/delta/tick-stats")
async def get_tick_stats():
    """Get tick processing statistics."""
    system = _get_system()
    return system.ticks.stats


@router.get("/delta/config")
async def get_config():
    """Get current system configuration."""
    system = _get_system()
    cfg = system.cfg
    return {
        "symbols": cfg.symbols,
        "timeframes": cfg.timeframes,
        "risk": {
            "capital": cfg.risk.capital,
            "risk_per_trade_pct": cfg.risk.risk_per_trade_pct,
            "max_daily_loss_pct": cfg.risk.max_daily_loss_pct,
            "max_trades_per_day": cfg.risk.max_trades_per_day,
            "sl_atr_multiplier": cfg.risk.sl_atr_multiplier,
            "tp_risk_multiplier": cfg.risk.tp_risk_multiplier,
        },
        "strategy": {
            "ema_fast": cfg.strategy.ema_fast,
            "ema_slow": cfg.strategy.ema_slow,
            "rsi_period": cfg.strategy.rsi_period,
            "rsi_bull": cfg.strategy.rsi_bull,
            "rsi_bear": cfg.strategy.rsi_bear,
            "volume_spike": cfg.strategy.volume_spike,
            "imbalance_threshold": cfg.strategy.imbalance_threshold,
        },
    }
