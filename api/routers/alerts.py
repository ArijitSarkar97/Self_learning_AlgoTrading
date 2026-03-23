"""
Alert system -- Telegram + Desktop notifications for trading signals.
Sends alerts when high-confidence signals fire.
"""
from fastapi import APIRouter, Query
from pydantic import BaseModel
from typing import Optional
import httpx
import json
import os
from datetime import datetime
from config.logging_config import get_logger

logger = get_logger(__name__)
router = APIRouter()

ALERTS_FILE = os.path.join(os.path.dirname(__file__), "..", "..", "db", "alerts_config.json")


def _load_config() -> dict:
    if os.path.exists(ALERTS_FILE):
        with open(ALERTS_FILE, "r") as f:
            return json.load(f)
    return {
        "telegram_bot_token": "",
        "telegram_chat_id": "",
        "enabled": False,
        "min_confidence": 0.75,
        "alert_on_buy": True,
        "alert_on_sell": True,
        "alert_history": [],
    }


def _save_config(data: dict):
    os.makedirs(os.path.dirname(ALERTS_FILE), exist_ok=True)
    with open(ALERTS_FILE, "w") as f:
        json.dump(data, f, indent=2, default=str)


async def send_telegram_message(bot_token: str, chat_id: str, message: str) -> bool:
    """Send a message via Telegram Bot API."""
    if not bot_token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(url, json={
                "chat_id": chat_id,
                "text": message,
                "parse_mode": "HTML",
            })
            return resp.status_code == 200
    except Exception as e:
        logger.error("Telegram send failed: %s", e)
        return False


async def send_signal_alert(
    ticker: str,
    signal: str,
    confidence: float,
    entry: float,
    sl: float,
    tp: float,
    strategy: str = "",
) -> bool:
    """Send alert for a trading signal if conditions met."""
    config = _load_config()
    if not config.get("enabled"):
        return False
    if confidence < config.get("min_confidence", 0.75):
        return False
    if signal == "BUY" and not config.get("alert_on_buy", True):
        return False
    if signal == "SELL" and not config.get("alert_on_sell", True):
        return False
    if signal == "HOLD":
        return False

    emoji = "\U0001f7e2" if signal == "BUY" else "\U0001f534"
    conf_pct = f"{confidence * 100:.0f}%"

    # Build message — include R:R only for BUY when entry > sl
    if signal == "BUY" and entry > sl and (entry - sl) > 0:
        rr = (tp - entry) / (entry - sl)
        message = (
            f"{emoji} <b>{signal} Signal -- {ticker}</b>\n\n"
            f"\U0001f4ca Confidence: <b>{conf_pct}</b>\n"
            f"\U0001f4b0 Entry: \u20b9{entry:.2f}\n"
            f"\U0001f6d1 Stop Loss: \u20b9{sl:.2f}\n"
            f"\U0001f3af Target: \u20b9{tp:.2f}\n"
            f"\U0001f4c8 R:R = 1:{rr:.1f}\n"
        )
    else:
        message = (
            f"{emoji} <b>{signal} Signal -- {ticker}</b>\n\n"
            f"\U0001f4ca Confidence: <b>{conf_pct}</b>\n"
            f"\U0001f4b0 Entry: \u20b9{entry:.2f}\n"
            f"\U0001f6d1 Stop Loss: \u20b9{sl:.2f}\n"
            f"\U0001f3af Target: \u20b9{tp:.2f}\n"
        )
    if strategy:
        message += f"\u26a1 Strategy: {strategy}\n"
    message += f"\u23f0 Time: {datetime.now().strftime('%H:%M:%S %d-%b')}"

    success = await send_telegram_message(
        config.get("telegram_bot_token", ""),
        config.get("telegram_chat_id", ""),
        message,
    )

    # Log alert
    alert_entry = {
        "ticker": ticker,
        "signal": signal,
        "confidence": confidence,
        "entry": entry,
        "time": datetime.now().isoformat(),
        "sent": success,
    }
    config.setdefault("alert_history", []).append(alert_entry)
    # Keep last 200 alerts
    config["alert_history"] = config["alert_history"][-200:]
    _save_config(config)

    return success


# ---- Endpoints ----------------------------------------------------------------


@router.get("/alerts/config")
async def get_alerts_config():
    """Get current alert configuration."""
    config = _load_config()
    # Mask token for security
    masked = {**config}
    if masked.get("telegram_bot_token"):
        t = masked["telegram_bot_token"]
        masked["telegram_bot_token"] = t[:8] + "..." + t[-4:] if len(t) > 12 else "****"
    return masked


@router.post("/alerts/config")
async def update_alerts_config(
    telegram_bot_token: Optional[str] = None,
    telegram_chat_id: Optional[str] = None,
    enabled: Optional[bool] = None,
    min_confidence: Optional[float] = None,
    alert_on_buy: Optional[bool] = None,
    alert_on_sell: Optional[bool] = None,
):
    """Update alert configuration."""
    config = _load_config()
    if telegram_bot_token is not None:
        config["telegram_bot_token"] = telegram_bot_token
    if telegram_chat_id is not None:
        config["telegram_chat_id"] = telegram_chat_id
    if enabled is not None:
        config["enabled"] = enabled
    if min_confidence is not None:
        config["min_confidence"] = min_confidence
    if alert_on_buy is not None:
        config["alert_on_buy"] = alert_on_buy
    if alert_on_sell is not None:
        config["alert_on_sell"] = alert_on_sell
    _save_config(config)
    return {"status": "updated"}


@router.post("/alerts/test")
async def test_telegram():
    """Send a test message to verify Telegram setup."""
    config = _load_config()
    success = await send_telegram_message(
        config.get("telegram_bot_token", ""),
        config.get("telegram_chat_id", ""),
        "\U0001f514 <b>Test Alert</b>\n\nYour trading alert system is working!\n\u23f0 "
        + datetime.now().strftime("%H:%M:%S %d-%b-%Y"),
    )
    return {"success": success}


@router.get("/alerts/history")
async def get_alert_history(limit: int = Query(50)):
    """Get recent alert history."""
    config = _load_config()
    history = config.get("alert_history", [])
    return {"alerts": history[-limit:]}


@router.post("/alerts/send")
async def manually_send_alert(
    ticker: str,
    signal: str,
    confidence: float,
    entry: float,
    sl: float,
    tp: float,
    strategy: str = "",
):
    """Manually trigger a signal alert."""
    success = await send_signal_alert(ticker, signal, confidence, entry, sl, tp, strategy)
    return {"sent": success}
