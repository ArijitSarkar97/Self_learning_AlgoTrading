from __future__ import annotations
import asyncio, uuid
from concurrent.futures import ThreadPoolExecutor
from fastapi import APIRouter, BackgroundTasks
import logging

router = APIRouter()
logger = logging.getLogger(__name__)
_executor = ThreadPoolExecutor(max_workers=2)
_training_jobs: dict[str, str] = {}  # task_id → status


def _do_train(ticker: str, interval: str, full: bool, task_id: str):
    _training_jobs[task_id] = "running"
    try:
        from models.ensemble.classifier import train as rf_train
        rf_train(ticker, interval=interval)
        _training_jobs[task_id] = "complete"
    except Exception as exc:
        _training_jobs[task_id] = f"error: {exc}"


@router.get("/models/{ticker}")
async def get_model_info(ticker: str):
    from data.storage import database as db
    db.init_db()
    result = {"ticker": ticker, "models": {}}
    for mtype in ("lstm", "rf", "ppo"):
        info = db.get_champion_info(ticker, mtype)
        if info:
            result["models"][mtype] = {
                "version": info.get("version"),
                "sharpe": info.get("sharpe_ratio"),
                "win_rate": info.get("win_rate"),
                "max_drawdown": info.get("max_drawdown"),
                "trained_at": info.get("trained_at"),
                "is_champion": bool(info.get("is_champion")),
                "file_path": info.get("file_path"),
            }
    return result


@router.post("/train/{ticker}")
async def trigger_training(ticker: str, interval: str = "15m", full: bool = False):
    task_id = str(uuid.uuid4())[:8]
    _training_jobs[task_id] = "queued"
    loop = asyncio.get_event_loop()
    loop.run_in_executor(_executor, _do_train, ticker, interval, full, task_id)
    return {"status": "training_started", "task_id": task_id}


@router.get("/train/status/{task_id}")
async def training_status(task_id: str):
    return {"task_id": task_id, "status": _training_jobs.get(task_id, "not_found")}
