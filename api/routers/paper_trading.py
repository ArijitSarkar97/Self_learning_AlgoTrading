"""
Paper Trading — virtual portfolio that auto-executes signals.
Tracks virtual positions, P&L, win rate, Sharpe in real-time.
Supports NSE/BSE/MCX/Crypto tickers.
"""
from fastapi import APIRouter, Query
from pydantic import BaseModel
from typing import Optional
from concurrent.futures import ThreadPoolExecutor
import asyncio
import json, os
from datetime import datetime, timedelta
from config.logging_config import get_logger

logger = get_logger(__name__)
router = APIRouter(tags=["paper-trading"])

PAPER_FILE = os.path.join(os.path.dirname(__file__), "..", "..", "db", "paper_trades.json")


# Data models
class PaperPosition(BaseModel):
    ticker: str
    side: str  # BUY or SELL
    entry_price: float
    current_price: float
    quantity: int
    sl: float
    tp: float
    trailing_sl: float
    entry_time: str
    pnl: float
    pnl_pct: float
    status: str  # OPEN, WIN, LOSS, MANUAL_EXIT


class PaperPortfolio(BaseModel):
    capital: float
    available: float
    positions: list[PaperPosition]
    closed_trades: list[PaperPosition]
    total_pnl: float
    win_rate: float
    total_trades: int
    wins: int
    losses: int
    sharpe_ratio: float
    max_drawdown_pct: float
    is_active: bool


# Helper functions to load/save paper trades to JSON
def _load_portfolio() -> dict:
    if os.path.exists(PAPER_FILE):
        with open(PAPER_FILE, "r") as f:
            return json.load(f)
    return {
        "capital": 1000000,
        "available": 1000000,
        "positions": [],
        "closed_trades": [],
        "is_active": False,
        "equity_curve": [],
    }


def _save_portfolio(data: dict):
    os.makedirs(os.path.dirname(PAPER_FILE), exist_ok=True)
    with open(PAPER_FILE, "w") as f:
        json.dump(data, f, indent=2, default=str)


def _calculate_stats(closed: list) -> dict:
    if not closed:
        return {"win_rate": 0, "wins": 0, "losses": 0, "sharpe_ratio": 0, "max_drawdown_pct": 0, "total_pnl": 0}
    wins = [t for t in closed if t.get("pnl", 0) > 0]
    losses = [t for t in closed if t.get("pnl", 0) <= 0]
    pnls = [t.get("pnl", 0) for t in closed]
    import numpy as np

    pnl_arr = np.array(pnls) if pnls else np.array([0])
    sharpe = float(np.mean(pnl_arr) / np.std(pnl_arr)) * np.sqrt(252) if np.std(pnl_arr) > 0 else 0
    # Max drawdown from cumulative P&L
    cum = np.cumsum(pnl_arr)
    peak = np.maximum.accumulate(cum)
    dd = peak - cum
    max_dd = float(np.max(dd)) if len(dd) > 0 else 0
    capital = 1000000
    return {
        "win_rate": len(wins) / len(closed) if closed else 0,
        "wins": len(wins),
        "losses": len(losses),
        "sharpe_ratio": round(sharpe, 2),
        "max_drawdown_pct": round(max_dd / capital * 100, 2),
        "total_pnl": round(sum(pnls), 2),
    }


# Endpoints
@router.get("/paper/portfolio")
async def get_paper_portfolio():
    """Get current paper trading portfolio state."""
    data = _load_portfolio()
    stats = _calculate_stats(data.get("closed_trades", []))
    positions = data.get("positions", [])
    # Calculate unrealized P&L for open positions
    unrealized = sum(p.get("pnl", 0) for p in positions)
    return {
        "capital": data["capital"],
        "available": data["available"],
        "positions": positions,
        "closed_trades": data.get("closed_trades", [])[-50:],  # Last 50
        "total_pnl": stats["total_pnl"] + unrealized,
        "win_rate": stats["win_rate"],
        "total_trades": len(data.get("closed_trades", [])),
        "wins": stats["wins"],
        "losses": stats["losses"],
        "sharpe_ratio": stats["sharpe_ratio"],
        "max_drawdown_pct": stats["max_drawdown_pct"],
        "is_active": data.get("is_active", False),
        "equity_curve": data.get("equity_curve", []),
    }


@router.post("/paper/toggle")
async def toggle_paper_trading():
    """Start/stop paper trading."""
    data = _load_portfolio()
    data["is_active"] = not data.get("is_active", False)
    _save_portfolio(data)
    return {"is_active": data["is_active"]}


@router.post("/paper/reset")
async def reset_paper_portfolio(capital: float = Query(1000000)):
    """Reset paper portfolio to starting capital."""
    data = {
        "capital": capital,
        "available": capital,
        "positions": [],
        "closed_trades": [],
        "is_active": False,
        "equity_curve": [],
    }
    _save_portfolio(data)
    return {"status": "reset", "capital": capital}


@router.post("/paper/execute-signal")
async def execute_signal(
    ticker: str,
    signal: str,
    entry_price: float,
    sl: float,
    tp: float,
    confidence: float = 0.7,
    capital_per_trade: float = 50000,
):
    """Execute a paper trade from a signal."""
    data = _load_portfolio()
    if not data.get("is_active", False):
        return {"error": "Paper trading is not active"}

    # Check if already have position in this ticker
    for p in data.get("positions", []):
        if p["ticker"] == ticker and p["status"] == "OPEN":
            return {"error": f"Already have open position in {ticker}"}

    quantity = max(1, int(capital_per_trade / entry_price))
    cost = quantity * entry_price
    if cost > data["available"]:
        return {"error": "Insufficient paper capital"}

    position = {
        "ticker": ticker,
        "side": signal,
        "entry_price": entry_price,
        "current_price": entry_price,
        "quantity": quantity,
        "sl": sl,
        "tp": tp,
        "trailing_sl": sl,
        "entry_time": datetime.now().isoformat(),
        "pnl": 0,
        "pnl_pct": 0,
        "status": "OPEN",
        "confidence": confidence,
    }
    data["positions"].append(position)
    data["available"] -= cost
    _save_portfolio(data)
    return {"status": "executed", "position": position}


def _is_crypto(ticker: str) -> bool:
    """Check if ticker is a crypto symbol (e.g. BTC-USD)."""
    return "-USD" in ticker.upper()


def _is_commodity(ticker: str) -> bool:
    """Check if ticker is an MCX commodity (e.g. CRUDEOIL.MCX)."""
    return ticker.upper().endswith(".MCX")


def _stock_fyers_allowed() -> bool:
    """
    Returns True if Indian stock market is still active (before 3:40 PM IST).
    After 3:40 PM, only commodities should hit Fyers (MCX open till 11:30 PM).
    """
    try:
        from zoneinfo import ZoneInfo
        now = datetime.now(ZoneInfo("Asia/Kolkata"))
        if now.weekday() > 4:  # Weekend
            return False
        from datetime import time as dtime
        return now.time() < dtime(15, 40)
    except Exception:
        return True  # Default allow if timezone check fails


def _get_live_price(ticker: str) -> float | None:
    """
    Get live price for a ticker (stocks & commodities only).
    - MCX commodities (.MCX): always use Fyers (MCX open 9:00-23:30)
    - Indian stocks (.NS/.BO): use Fyers only before 3:40 PM IST
    Crypto is handled separately via Delta Exchange tab.
    """
    price = None
    if _is_crypto(ticker):
        logger.debug(f"Skipping crypto ticker {ticker} — use Delta Exchange tab")
        return None
    elif _is_commodity(ticker):
        # MCX commodities — always fetch from Fyers (open till 23:30)
        try:
            from data.ingestion.fyers_fetcher import get_quote
            quote = get_quote(ticker)
            if quote and "ltp" in quote:
                price = float(quote["ltp"])
        except Exception as e:
            logger.warning(f"Fyers price fetch failed for {ticker}: {e}")
    else:
        # Indian stocks — only fetch during market hours (before 3:40 PM IST)
        if not _stock_fyers_allowed():
            logger.debug(f"Skipping Fyers for {ticker} — after 3:40 PM IST")
            return None
        try:
            from data.ingestion.fyers_fetcher import get_quote
            quote = get_quote(ticker)
            if quote and "ltp" in quote:
                price = float(quote["ltp"])
        except Exception as e:
            logger.warning(f"Fyers price fetch failed for {ticker}: {e}")

    # Reject zero/negative prices — data source returned garbage
    if price is not None and price > 0:
        return price
    if price is not None:
        logger.warning(f"Rejected invalid price {price} for {ticker}")
    return None


def _update_position_price(pos: dict, ltp: float) -> None:
    """Update a position's P&L, trailing SL, and status based on live price."""
    pos["current_price"] = ltp

    if pos["side"] == "BUY":
        pos["pnl"] = round((ltp - pos["entry_price"]) * pos["quantity"], 2)
        pos["pnl_pct"] = round((ltp - pos["entry_price"]) / pos["entry_price"] * 100, 2)
        new_trail = ltp - (pos["entry_price"] - pos["sl"])
        if new_trail > pos.get("trailing_sl", pos["sl"]):
            pos["trailing_sl"] = round(new_trail, 2)
        if ltp <= pos.get("trailing_sl", pos["sl"]):
            pos["status"] = "LOSS" if pos["pnl"] < 0 else "WIN"
        elif ltp >= pos["tp"]:
            pos["status"] = "WIN"
    else:  # SELL (short)
        pos["pnl"] = round((pos["entry_price"] - ltp) * pos["quantity"], 2)
        pos["pnl_pct"] = round((pos["entry_price"] - ltp) / pos["entry_price"] * 100, 2)
        new_trail = ltp + (pos["sl"] - pos["entry_price"])
        if new_trail < pos.get("trailing_sl", pos["sl"]):
            pos["trailing_sl"] = round(new_trail, 2)
        if ltp >= pos.get("trailing_sl", pos["sl"]):
            pos["status"] = "LOSS" if pos["pnl"] < 0 else "WIN"
        elif ltp <= pos["tp"]:
            pos["status"] = "WIN"


def _finalize_updates(data: dict, positions: list) -> dict:
    """Move closed positions, update equity curve, save portfolio."""
    still_open = [p for p in positions if p["status"] == "OPEN"]
    newly_closed = [p for p in positions if p["status"] != "OPEN"]
    data["positions"] = still_open
    data["closed_trades"] = data.get("closed_trades", []) + newly_closed

    for p in newly_closed:
        data["available"] += p["entry_price"] * p["quantity"] + p["pnl"]

    total_equity = data["available"] + sum(
        p["entry_price"] * p["quantity"] + p.get("pnl", 0) for p in still_open
    )
    data.setdefault("equity_curve", []).append({
        "time": datetime.now().isoformat(),
        "equity": round(total_equity, 2),
    })

    _save_portfolio(data)
    return {"updated": len(positions), "closed": len(newly_closed), "positions": still_open}


@router.post("/paper/update-prices")
async def update_paper_prices():
    """
    Update all paper positions with latest live prices.
    Automatically routes to Fyers for stocks/commodities and yfinance for crypto.
    """
    data = _load_portfolio()
    positions = data.get("positions", [])

    for pos in positions:
        if pos["status"] != "OPEN":
            continue
        try:
            ltp = _get_live_price(pos["ticker"])
            if ltp is not None:
                _update_position_price(pos, ltp)
        except Exception as e:
            logger.warning(f"Paper price update failed for {pos['ticker']}: {e}")

    return _finalize_updates(data, positions)


@router.post("/paper/close/{ticker}")
async def close_paper_position(ticker: str):
    """Manually close a paper position."""
    data = _load_portfolio()
    positions = data.get("positions", [])
    closed = None
    for i, p in enumerate(positions):
        if p["ticker"] == ticker and p["status"] == "OPEN":
            p["status"] = "MANUAL_EXIT"
            closed = positions.pop(i)
            break

    if not closed:
        return {"error": f"No open position found for {ticker}"}

    data["positions"] = positions
    data["closed_trades"] = data.get("closed_trades", []) + [closed]
    data["available"] += closed["entry_price"] * closed["quantity"] + closed.get("pnl", 0)
    _save_portfolio(data)
    return {"status": "closed", "position": closed}


_scan_executor = ThreadPoolExecutor(max_workers=2)


def _scan_and_generate_signals(tickers: list[str], interval: str, capital_per_trade: float) -> list[dict]:
    """Scan tickers, generate signals, return tradeable ones."""
    from strategy.signal_generator import generate_signal
    results = []
    for ticker in tickers:
        try:
            sig = generate_signal(ticker, interval=interval)
            if sig and sig.get("signal") in ("BUY", "SELL") and sig.get("confidence", 0) >= 0.6:
                entry = sig.get("entry_price", 0)
                sl = sig.get("stop_loss", 0)
                tp = sig.get("take_profit", 0)
                if entry > 0 and sl > 0 and tp > 0:
                    results.append({
                        "ticker": ticker,
                        "signal": sig["signal"],
                        "entry_price": entry,
                        "sl": sl,
                        "tp": tp,
                        "confidence": sig.get("confidence", 0.6),
                        "capital_per_trade": capital_per_trade,
                    })
        except Exception as e:
            logger.warning(f"Scan failed for {ticker}: {e}")
    return results


@router.post("/paper/auto-scan")
async def auto_scan_and_trade(
    market: str = Query("nse", description="Market to scan: nse, commodity, all"),
    interval: str = Query("15m"),
    capital_per_trade: float = Query(50000),
    min_confidence: float = Query(0.6),
):
    """
    Scan tickers for signals and auto-execute paper trades.
    Markets: nse (top 30), commodity, all (stocks + commodities).
    """
    from config.settings import WATCHLIST, COMMODITY_WATCHLIST

    if market == "nse":
        tickers = WATCHLIST[:30]
    elif market == "commodity":
        tickers = COMMODITY_WATCHLIST
    else:
        tickers = WATCHLIST[:30] + COMMODITY_WATCHLIST

    data = _load_portfolio()
    if not data.get("is_active", False):
        return {"error": "Paper trading is not active. Toggle it on first."}

    # Get existing open tickers to avoid duplicates
    open_tickers = {p["ticker"] for p in data.get("positions", []) if p["status"] == "OPEN"}

    # Filter out tickers we already hold
    scan_tickers = [t for t in tickers if t not in open_tickers]
    if not scan_tickers:
        return {"scanned": 0, "executed": 0, "message": "Already holding positions in all tickers"}

    # Scan for signals in background thread
    loop = asyncio.get_event_loop()
    signals = await loop.run_in_executor(
        _scan_executor, _scan_and_generate_signals, scan_tickers, interval, capital_per_trade
    )

    # Filter by min confidence
    signals = [s for s in signals if s["confidence"] >= min_confidence]

    # Execute trades
    executed = []
    for sig in signals:
        entry = sig["entry_price"]
        quantity = max(1, int(sig["capital_per_trade"] / entry))
        cost = quantity * entry

        # Reload portfolio for each trade (in case available changed)
        data = _load_portfolio()
        if cost > data["available"]:
            continue

        position = {
            "ticker": sig["ticker"],
            "side": sig["signal"],
            "entry_price": entry,
            "current_price": entry,
            "quantity": quantity,
            "sl": sig["sl"],
            "tp": sig["tp"],
            "trailing_sl": sig["sl"],
            "entry_time": datetime.now().isoformat(),
            "pnl": 0,
            "pnl_pct": 0,
            "status": "OPEN",
            "confidence": sig["confidence"],
        }
        data["positions"].append(position)
        data["available"] -= cost
        _save_portfolio(data)
        executed.append({
            "ticker": sig["ticker"],
            "signal": sig["signal"],
            "entry": entry,
            "quantity": quantity,
            "confidence": sig["confidence"],
        })

    return {
        "market": market,
        "scanned": len(scan_tickers),
        "signals_found": len(signals),
        "executed": len(executed),
        "trades": executed,
    }


@router.post("/paper/update-crypto-prices")
async def update_crypto_prices():
    """Alias — now /paper/update-prices handles all markets automatically."""
    return await update_paper_prices()
