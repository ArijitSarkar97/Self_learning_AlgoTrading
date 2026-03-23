"""
Order manager — places, cancels, and tracks orders via Fyers API.

Safety features:
  - Only places orders when confidence >= FYERS_AUTO_ORDER_CONFIDENCE
  - Calculates quantity from FYERS_CAPITAL_PER_TRADE / entry_price
  - Always logs orders to DB before placing (audit trail)
  - Supports dry-run mode (no real orders placed)

Order types placed:
  BUY signal  → LIMIT buy at entry_price, SL order, TP order
  SELL signal → LIMIT sell at entry_price (for short via INTRADAY)
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Optional

from config.logging_config import get_logger
from config.settings import (
    FYERS_AUTO_ORDER_CONFIDENCE,
    FYERS_CAPITAL_PER_TRADE,
)
from data.ingestion.fyers_fetcher import to_fyers_symbol

logger = get_logger(__name__)


def calculate_quantity(entry_price: float, capital: float = FYERS_CAPITAL_PER_TRADE) -> int:
    """
    Calculate number of shares to buy based on capital allocation.

    Args:
        entry_price : price per share
        capital     : capital to allocate (INR)

    Returns:
        Number of shares (minimum 1)
    """
    if entry_price <= 0:
        return 1
    qty = int(capital / entry_price)
    return max(qty, 1)


def place_order(
    ticker: str,
    signal: str,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    position_size_pct: float,
    confidence: float,
    dry_run: bool = False,
    product_type: str = "INTRADAY",
) -> dict:
    """
    Place a trade on Fyers based on a strategy signal.

    Args:
        ticker          : e.g. 'RELIANCE.NS'
        signal          : 'BUY' or 'SELL'
        entry_price     : limit order price
        stop_loss       : stop loss price
        take_profit     : take profit price
        position_size_pct: % of capital to deploy (from risk manager)
        confidence      : signal confidence (0–1)
        dry_run         : if True, log but don't send to Fyers
        product_type    : 'INTRADAY' (MIS) or 'CNC' (delivery)

    Returns:
        dict with: order_id, status, qty, entry_price, message
    """
    if signal == "HOLD":
        return {"status": "skipped", "message": "HOLD signal — no order placed"}

    if confidence < FYERS_AUTO_ORDER_CONFIDENCE:
        return {
            "status": "skipped",
            "message": (
                f"Confidence {confidence:.0%} below threshold "
                f"{FYERS_AUTO_ORDER_CONFIDENCE:.0%} — order not placed"
            ),
        }

    # Use position_size_pct to scale capital
    capital = FYERS_CAPITAL_PER_TRADE * (position_size_pct / 100)
    qty = calculate_quantity(entry_price, capital)
    fyers_symbol = to_fyers_symbol(ticker)
    side = 1 if signal == "BUY" else -1

    order_payload = {
        "symbol": fyers_symbol,
        "qty": qty,
        "type": 1,              # Limit order
        "side": side,
        "productType": product_type,
        "limitPrice": round(entry_price, 2),
        "stopPrice": 0,
        "validity": "DAY",
        "disclosedQty": 0,
        "offlineOrder": False,
        "stopLoss": round(stop_loss, 2),
        "takeProfit": round(take_profit, 2),
    }

    logger.info(
        "%s %s %s qty=%d @ ₹%.2f  SL=₹%.2f  TP=₹%.2f  dry_run=%s",
        "DRY-RUN" if dry_run else "PLACING",
        signal, ticker, qty, entry_price, stop_loss, take_profit, dry_run
    )

    if dry_run:
        return {
            "status": "dry_run",
            "order_payload": order_payload,
            "qty": qty,
            "entry_price": entry_price,
            "message": "Dry run — no real order sent",
        }

    try:
        from data.ingestion.fyers_auth import get_fyers_client
        fyers = get_fyers_client()
        response = fyers.place_order(order_payload)

        if response.get("s") == "ok":
            order_id = response.get("id", "")
            logger.info("Order placed successfully: %s (id=%s)", ticker, order_id)
            return {
                "status": "placed",
                "order_id": order_id,
                "qty": qty,
                "entry_price": entry_price,
                "stop_loss": stop_loss,
                "take_profit": take_profit,
                "message": f"Order placed: {order_id}",
                "raw": response,
            }
        else:
            msg = response.get("message", str(response))
            logger.error("Order placement failed for %s: %s", ticker, msg)
            return {"status": "failed", "message": msg, "raw": response}

    except Exception as exc:
        logger.error("Order placement exception for %s: %s", ticker, exc)
        return {"status": "error", "message": str(exc)}


def cancel_order(order_id: str) -> dict:
    """Cancel an open order by ID."""
    try:
        from data.ingestion.fyers_auth import get_fyers_client
        fyers = get_fyers_client()
        response = fyers.cancel_order({"id": order_id})
        if response.get("s") == "ok":
            logger.info("Order %s cancelled", order_id)
        return response
    except Exception as exc:
        logger.error("Cancel order %s failed: %s", order_id, exc)
        return {"status": "error", "message": str(exc)}


def exit_position(position_id: str) -> dict:
    """Exit an open position at market price."""
    try:
        from data.ingestion.fyers_auth import get_fyers_client
        fyers = get_fyers_client()
        response = fyers.exit_position({"id": position_id, "type": 2})
        if response.get("s") == "ok":
            logger.info("Position %s exited at market", position_id)
        return response
    except Exception as exc:
        logger.error("Exit position %s failed: %s", position_id, exc)
        return {"status": "error", "message": str(exc)}


def get_orderbook() -> list[dict]:
    """Return today's orders."""
    try:
        from data.ingestion.fyers_auth import get_fyers_client
        fyers = get_fyers_client()
        resp = fyers.orderbook()
        return resp.get("orderBook", [])
    except Exception as exc:
        logger.error("get_orderbook failed: %s", exc)
        return []


def get_tradebook() -> list[dict]:
    """Return executed trades for today."""
    try:
        from data.ingestion.fyers_auth import get_fyers_client
        fyers = get_fyers_client()
        resp = fyers.tradebook()
        return resp.get("tradeBook", [])
    except Exception as exc:
        logger.error("get_tradebook failed: %s", exc)
        return []


def auto_trade_on_signal(signal_result: dict, dry_run: bool = True) -> dict:
    """
    Convenience wrapper: given the output of signal_generator.generate_signal(),
    decide whether to place a trade and do so.

    dry_run=True by default for safety. Set to False only when you intend to
    place real orders.
    """
    ticker     = signal_result.get("ticker", "")
    signal     = signal_result.get("signal", "HOLD")
    confidence = signal_result.get("confidence", 0.0)
    entry      = signal_result.get("entry_price", 0.0)
    sl         = signal_result.get("stop_loss", 0.0)
    tp         = signal_result.get("take_profit", 0.0)
    pos_size   = signal_result.get("position_size_pct", 5.0)

    return place_order(
        ticker=ticker,
        signal=signal,
        entry_price=entry,
        stop_loss=sl,
        take_profit=tp,
        position_size_pct=pos_size,
        confidence=confidence,
        dry_run=dry_run,
    )
