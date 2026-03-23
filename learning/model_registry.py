"""
High-level model registry helpers for the continuous learning loop.

Wraps db.register_model + evaluator.evaluate_and_promote into one
clean call per model type after training.
"""

from __future__ import annotations

from config.logging_config import get_logger
from data.storage import database as db
from learning.evaluator import evaluate_and_promote

logger = get_logger(__name__)


def register_and_evaluate(
    ticker: str,
    model_type: str,           # 'lstm', 'rf', 'ppo'
    version: int,
    file_path: str,
    sharpe: float,
    win_rate: float,
    max_drawdown: float,
) -> bool:
    """
    Register a newly trained model and decide whether to promote it.

    Returns True if promoted to champion.
    """
    db.register_model(
        ticker=ticker,
        model_type=model_type,
        version=version,
        file_path=file_path,
        sharpe=sharpe,
        win_rate=win_rate,
        max_drawdown=max_drawdown,
    )

    promoted = evaluate_and_promote(
        ticker=ticker,
        model_type=model_type,
        challenger_version=version,
        challenger_sharpe=sharpe,
        challenger_win_rate=win_rate,
        challenger_max_drawdown=max_drawdown,
    )

    return promoted


def get_all_champion_versions(ticker: str) -> dict:
    """Return current champion version numbers for all model types."""
    result = {}
    for mtype in ("lstm", "rf", "ppo"):
        info = db.get_champion_info(ticker, mtype)
        result[mtype] = info["version"] if info else None
    return result
