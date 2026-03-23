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

from api.routers import watchlist, signals, history, portfolio, models, backtest, scanner, hft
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

# CORS: allow Vite dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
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


# Serve built frontend in production
frontend_dist = Path(__file__).parent.parent / "frontend" / "dist"
if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
