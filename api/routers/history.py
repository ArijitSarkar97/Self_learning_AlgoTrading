from __future__ import annotations
import asyncio
from concurrent.futures import ThreadPoolExecutor
from fastapi import APIRouter, Query
from api.schemas.market import HistoryBar
import pandas as pd, logging, pytz

router = APIRouter()
logger = logging.getLogger(__name__)
_executor = ThreadPoolExecutor(max_workers=2)
IST = pytz.timezone("Asia/Kolkata")


def _fetch_history(ticker: str, interval: str, days: int) -> list[dict]:
    from data.storage import database as db
    from datetime import datetime, timedelta
    db.init_db()

    # Try multiple interval aliases for DB lookup
    interval_aliases = {
        "1h": ["1h", "60m"],
        "60m": ["60m", "1h"],
        "1w": ["1w", "1wk"],
        "1wk": ["1wk", "1w"],
    }
    aliases = interval_aliases.get(interval, [interval])

    df = pd.DataFrame()
    for alias in aliases:
        df = db.get_prices(ticker, alias)
        if not df.empty:
            break

    if df.empty or len(df) < 10:
        from data.ingestion.fetcher import fetch_with_fallback
        df = fetch_with_fallback(ticker, interval=interval, days=days)
        if not df.empty:
            db.upsert_prices(df, ticker=ticker, interval=interval)

    if df.empty:
        return []

    # Trim to requested number of days from the end
    if days and not df.empty:
        cutoff = datetime.now() - timedelta(days=days)
        df = df[df["datetime"] >= cutoff].reset_index(drop=True)

    is_daily_or_weekly = interval in ("1d", "D", "1w", "W", "1wk", "1M")

    # Convert datetime to Unix timestamp (seconds)
    result = []
    for _, row in df.iterrows():
        dt = row["datetime"]
        if hasattr(dt, "timestamp"):
            if is_daily_or_weekly:
                # lightweight-charts expects daily bars at midnight UTC
                # Normalize to midnight of that date
                ts = int(pd.Timestamp(dt.date()).timestamp())
            else:
                ts = int(dt.timestamp())
        else:
            ts = int(pd.Timestamp(dt).timestamp())
        result.append({
            "time": ts,
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": int(row["volume"]),
        })
    return result


@router.get("/history/{ticker}", response_model=list[HistoryBar])
async def get_history(
    ticker: str,
    interval: str = Query("15m"),
    days: int = Query(30),
):
    loop = asyncio.get_event_loop()
    bars = await loop.run_in_executor(_executor, _fetch_history, ticker, interval, days)
    return bars
