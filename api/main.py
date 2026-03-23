"""
FastAPI trading dashboard backend.

Run with:
    python -m api.main
  or
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

The server imports directly from the existing Python trading system.
"""

from __future__ import annotations

import asyncio
import sys
import os

# Make project root importable when running uvicorn from project directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from api.routers import (
    watchlist, signals, history, portfolio, models, backtest, scanner, hft,
    paper_trading, alerts, strategy_leaderboard, risk, confluence,
    sentiment, regime, scheduler, walk_forward, delta_trading,
)
from api.websocket.manager import manager
from api.websocket.price_feed import price_feed_loop
from config.logging_config import setup_logging

setup_logging("INFO")

# Debug: pre-import pandas_ta so it's in module cache before threads start
try:
    import pandas_ta as _pta
    print(f"[startup] pandas_ta loaded OK from {_pta.__file__}", flush=True)
except Exception as _e:
    print(f"[startup] pandas_ta FAILED: {_e}", flush=True)

app = FastAPI(
    title="Stock Strategy Dashboard API",
    description="Self-learning NSE/BSE/MCX trading system dashboard",
    version="1.0.0",
)

# Global exception handler to catch unhandled errors with full tracebacks
from fastapi.responses import JSONResponse
from starlette.requests import Request
import traceback as _tb

@app.exception_handler(Exception)
async def _global_exception_handler(request: Request, exc: Exception):
    tb_str = _tb.format_exception(type(exc), exc, exc.__traceback__)
    print(f"[UNHANDLED ERROR] {request.url}\n{''.join(tb_str)}", flush=True)
    return JSONResponse(status_code=500, content={"error": str(exc), "type": type(exc).__name__})

# CORS: allow Vite dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:5174", "http://127.0.0.1:5174"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount routers
app.include_router(watchlist.router, prefix="/api", tags=["Watchlist"])
app.include_router(signals.router, prefix="/api", tags=["Signals"])
app.include_router(history.router, prefix="/api", tags=["History"])
app.include_router(portfolio.router, prefix="/api", tags=["Portfolio"])
app.include_router(models.router, prefix="/api", tags=["Models"])
app.include_router(backtest.router, prefix="/api", tags=["Backtest"])
app.include_router(scanner.router, prefix="/api", tags=["Scanner"])
app.include_router(hft.router, prefix="/api", tags=["HFT"])
app.include_router(paper_trading.router, prefix="/api", tags=["Paper Trading"])
app.include_router(alerts.router, prefix="/api", tags=["Alerts"])
app.include_router(strategy_leaderboard.router, prefix="/api", tags=["Strategy Leaderboard"])
app.include_router(risk.router, prefix="/api", tags=["Risk"])
app.include_router(confluence.router, prefix="/api", tags=["Confluence"])
app.include_router(sentiment.router, prefix="/api", tags=["Sentiment"])
app.include_router(regime.router, prefix="/api", tags=["Regime"])
app.include_router(scheduler.router, prefix="/api", tags=["Scheduler"])
app.include_router(walk_forward.router, prefix="/api", tags=["Walk-Forward"])
app.include_router(delta_trading.router, prefix="/api", tags=["Delta Trading"])


@app.websocket("/ws/prices")
async def websocket_prices(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            try:
                await asyncio.wait_for(websocket.receive_text(), timeout=30)
            except asyncio.TimeoutError:
                pass  # Keep alive
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception:
        manager.disconnect(websocket)


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "trading-dashboard"}


@app.on_event("startup")
async def startup_event():
    from data.storage.database import init_db
    init_db()
    asyncio.create_task(price_feed_loop())
    asyncio.create_task(_background_data_refresh())
    asyncio.create_task(_post_market_collection_loop())


async def _background_data_refresh():
    """Fetch latest data for all tickers on startup (runs in background)."""
    import concurrent.futures
    await asyncio.sleep(5)  # let the server start first

    def _run_incremental():
        try:
            from data.ingestion.bulk_loader import bulk_load
            from config.settings import WATCHLIST, COMMODITY_WATCHLIST, CRYPTO_WATCHLIST
            from config.logging_config import get_logger
            log = get_logger("startup_refresh")
            all_tickers = WATCHLIST + COMMODITY_WATCHLIST + CRYPTO_WATCHLIST
            log.info("Background data refresh: %d tickers", len(all_tickers))
            bulk_load(
                tickers=all_tickers,
                intervals=["15m", "1d"],
                incremental=True,
                delay_between_tickers=0.3,
            )
            log.info("Background data refresh complete")
        except Exception as e:
            import logging
            logging.getLogger("startup_refresh").warning("Background refresh failed: %s", e)

    loop = asyncio.get_event_loop()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        await loop.run_in_executor(pool, _run_incremental)


async def _post_market_collection_loop():
    """
    Run daily at 3:30 PM IST — bulk fetch all Indian stock data across timeframes.
    After this, the price feed stops hitting Fyers for stocks (3:40 PM cutoff).
    MCX commodities continue fetching since MCX is open until 11:30 PM.
    """
    import logging
    import concurrent.futures
    from datetime import datetime, time as dtime
    from zoneinfo import ZoneInfo

    IST = ZoneInfo("Asia/Kolkata")
    TARGET_TIME = dtime(15, 30)
    MARKET_DAYS = {0, 1, 2, 3, 4}

    collected_today = False
    last_date = None

    while True:
        now = datetime.now(IST)
        today = now.date()

        # Reset flag at midnight
        if last_date != today:
            collected_today = False
            last_date = today

        # Check if it's time: 3:30 PM IST on a weekday, not yet collected
        if (
            now.weekday() in MARKET_DAYS
            and now.time() >= TARGET_TIME
            and not collected_today
        ):
            collected_today = True
            logging.getLogger("post_market").info(
                "3:30 PM IST — starting post-market data collection for all Indian stocks"
            )

            def _collect():
                try:
                    from data.ingestion.bulk_loader import bulk_load
                    from config.settings import WATCHLIST

                    bulk_load(
                        tickers=WATCHLIST,
                        intervals=["5m", "15m", "1h", "1d"],
                        incremental=True,
                        delay_between_tickers=0.3,
                    )
                    logging.getLogger("post_market").info(
                        "Post-market collection complete for %d stocks", len(WATCHLIST)
                    )
                except Exception as e:
                    logging.getLogger("post_market").error(
                        "Post-market collection failed: %s", e
                    )

            loop = asyncio.get_event_loop()
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                await loop.run_in_executor(pool, _collect)

        await asyncio.sleep(30)  # Check every 30 seconds


# Serve built frontend in production
frontend_dist = Path(__file__).parent.parent / "frontend" / "dist"
if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
