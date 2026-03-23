from __future__ import annotations
from fastapi import APIRouter
from api.schemas.signal import WatchlistItem, SignalResponse
from config.settings import WATCHLIST, COMMODITY_WATCHLIST, CRYPTO_WATCHLIST
import logging

router = APIRouter()
logger = logging.getLogger(__name__)


def _ticker_meta(ticker: str) -> dict:
    if ticker.endswith(".NS"):
        return {"display_name": ticker[:-3], "exchange": "NSE", "asset_type": "equity"}
    if ticker.endswith(".BO"):
        return {"display_name": ticker[:-3], "exchange": "BSE", "asset_type": "equity"}
    if ticker.endswith(".MCX"):
        return {"display_name": ticker[:-4], "exchange": "MCX", "asset_type": "commodity"}
    if ticker.endswith("-USD"):
        return {"display_name": ticker[:-4], "exchange": "CRYPTO", "asset_type": "equity"}
    return {"display_name": ticker, "exchange": "NSE", "asset_type": "equity"}


@router.get("/tickers", response_model=list[str])
async def get_tickers():
    """Return all available ticker symbols."""
    return WATCHLIST + COMMODITY_WATCHLIST + CRYPTO_WATCHLIST


@router.get("/watchlist", response_model=list[WatchlistItem])
async def get_watchlist():
    all_tickers = WATCHLIST + COMMODITY_WATCHLIST

    # Get latest signals from DB (fast, no model inference)
    from data.storage import database as db
    db.init_db()

    signal_map = {}
    try:
        with db.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT s.* FROM signals s
                INNER JOIN (
                    SELECT ticker, MAX(datetime_generated) as max_dt
                    FROM signals GROUP BY ticker
                ) latest ON s.ticker = latest.ticker AND s.datetime_generated = latest.max_dt
                """
            ).fetchall()
        for row in rows:
            d = dict(row)
            import json
            rationale = json.loads(d.get("rationale_json") or "{}")
            versions = json.loads(d.get("model_version") or "{}")
            signal_map[d["ticker"]] = SignalResponse(
                signal_id=d.get("id"),
                ticker=d["ticker"],
                interval=d.get("interval", "15m"),
                signal=d.get("signal", "HOLD"),
                confidence=float(d.get("confidence", 0)),
                entry_price=float(d.get("entry_price") or 0),
                stop_loss=d.get("stop_loss"),
                take_profit=d.get("take_profit"),
                sl_pct=None,
                tp_pct=None,
                position_size_pct=d.get("position_size_pct"),
            )
    except Exception as exc:
        logger.warning("Could not load signals from DB: %s", exc)

    # Get live prices (best-effort)
    price_map = {}
    try:
        from data.ingestion.fyers_fetcher import get_quotes_bulk
        price_map = get_quotes_bulk(all_tickers)
    except Exception:
        pass

    items = []
    for ticker in all_tickers:
        meta = _ticker_meta(ticker)
        q = price_map.get(ticker, {})
        items.append(WatchlistItem(
            ticker=ticker,
            display_name=meta["display_name"],
            exchange=meta["exchange"],
            asset_type=meta["asset_type"],
            latest_signal=signal_map.get(ticker),
            live_price=q.get("ltp"),
            change_pct=q.get("change_pct"),
            high=q.get("high"),
            low=q.get("low"),
            volume=q.get("volume"),
        ))
    return items
