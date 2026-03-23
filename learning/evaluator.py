"""
Champion vs challenger model evaluation.

Compares a newly trained model against the current champion using:
  Primary  : Sharpe ratio on walk-forward backtest
  Secondary: Win rate >= 50%
  Guard    : Max drawdown < 25%
"""

from __future__ import annotations

from config.logging_config import get_logger
from config.settings import CHAMPION_SHARPE_THRESHOLD, MIN_WIN_RATE, MAX_DRAWDOWN

logger = get_logger(__name__)


def should_promote(
    champion_sharpe: float,
    challenger_sharpe: float,
    challenger_win_rate: float,
    challenger_max_drawdown: float,
) -> tuple[bool, str]:
    """
    Decide whether to promote the challenger model.

    Returns:
        (promote: bool, reason: str)
    """
    if challenger_win_rate < MIN_WIN_RATE:
        return False, f"Win rate too low: {challenger_win_rate:.1%} < {MIN_WIN_RATE:.0%}"

    if challenger_max_drawdown > MAX_DRAWDOWN:
        return False, f"Max drawdown too high: {challenger_max_drawdown:.1%} > {MAX_DRAWDOWN:.0%}"

    threshold = champion_sharpe * CHAMPION_SHARPE_THRESHOLD
    if challenger_sharpe >= threshold:
        return True, (
            f"Challenger Sharpe {challenger_sharpe:.3f} >= "
            f"{CHAMPION_SHARPE_THRESHOLD:.0%} of champion {champion_sharpe:.3f}"
        )

    return False, (
        f"Challenger Sharpe {challenger_sharpe:.3f} < "
        f"required {threshold:.3f} (champion={champion_sharpe:.3f})"
    )


def evaluate_and_promote(
    ticker: str,
    model_type: str,
    challenger_version: int,
    challenger_sharpe: float,
    challenger_win_rate: float,
    challenger_max_drawdown: float,
) -> bool:
    """
    Compare challenger to champion and promote if warranted.
    Updates the model_registry in the DB.

    Returns True if challenger was promoted.
    """
    from data.storage import database as db

    champion = db.get_champion_info(ticker, model_type)

    if champion is None:
        # No champion exists — automatically promote the first model
        db.promote_champion(ticker, model_type, challenger_version)
        logger.info(
            "First %s model for %s — automatically promoted v%d",
            model_type, ticker, challenger_version
        )
        return True

    champion_sharpe = float(champion.get("sharpe_ratio") or 0.0)

    promote, reason = should_promote(
        champion_sharpe=champion_sharpe,
        challenger_sharpe=challenger_sharpe,
        challenger_win_rate=challenger_win_rate,
        challenger_max_drawdown=challenger_max_drawdown,
    )

    if promote:
        db.promote_champion(ticker, model_type, challenger_version)
        logger.info(
            "PROMOTED %s v%d for %s: %s",
            model_type, challenger_version, ticker, reason
        )
    else:
        logger.info(
            "Kept champion %s v%d for %s. Reason: %s",
            model_type, champion["version"], ticker, reason
        )

    return promote
