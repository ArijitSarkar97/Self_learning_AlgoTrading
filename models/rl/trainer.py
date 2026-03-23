"""Train or incrementally update the PPO RL agent for a ticker."""

from __future__ import annotations

import pandas as pd

from config.logging_config import get_logger, setup_logging
from config.settings import (
    RL_INITIAL_TIMESTEPS,
    RL_INCREMENTAL_TIMESTEPS,
    SAVED_MODELS_DIR,
)
from data.storage import database as db
from models.rl.environment import TradingEnv
from models.rl.agent import build_agent, load_champion_agent, save_agent

logger = get_logger(__name__)


def train(
    ticker: str,
    interval: str = "15m",
    incremental: bool = False,
) -> dict:
    """
    Train (or fine-tune) a PPO agent for the given ticker.

    Args:
        ticker      : e.g. 'RELIANCE.NS'
        interval    : data interval to pull features for
        incremental : if True, continue training from the champion

    Returns:
        dict with version and file path
    """
    db.init_db()
    df = db.get_features(ticker, interval)
    if len(df) < 100:
        raise ValueError(f"Not enough data for {ticker}: {len(df)} rows (need >100)")

    # Fill missing features
    df = df.ffill().bfill()

    env = TradingEnv(df)
    version = db.next_model_version(ticker, "ppo")

    timesteps = RL_INCREMENTAL_TIMESTEPS if incremental else RL_INITIAL_TIMESTEPS

    if incremental:
        agent = load_champion_agent(ticker, env)
        if agent is None:
            logger.info("No PPO champion — training from scratch")
            agent = build_agent(env)
    else:
        agent = build_agent(env)

    logger.info(
        "Training PPO for %s (%d timesteps, incremental=%s)",
        ticker, timesteps, incremental
    )
    agent.learn(total_timesteps=timesteps, progress_bar=True)

    file_path = save_agent(agent, ticker, version)

    return {
        "version": version,
        "file_path": file_path,
        "timesteps": timesteps,
    }


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    setup_logging()
    parser = argparse.ArgumentParser(description="Train PPO RL agent for a ticker")
    parser.add_argument("ticker")
    parser.add_argument("--interval", default="15m")
    parser.add_argument("--incremental", action="store_true")
    args = parser.parse_args()

    result = train(args.ticker, args.interval, incremental=args.incremental)
    print(result)
