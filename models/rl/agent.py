"""
PPO agent via stable-baselines3.
Handles saving, loading, and incremental training.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config.logging_config import get_logger
from config.settings import SAVED_MODELS_DIR
from data.storage import database as db

logger = get_logger(__name__)


def _get_ppo():
    try:
        from stable_baselines3 import PPO
        return PPO
    except ImportError:
        raise ImportError("stable-baselines3 not installed. Run: pip install stable-baselines3")


def build_agent(env, learning_rate: float = 3e-4, n_steps: int = 2048):
    """Create a new PPO agent for the given environment."""
    PPO = _get_ppo()
    return PPO(
        "MlpPolicy",
        env,
        verbose=0,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
    )


def load_champion_agent(ticker: str, env):
    """Load the champion PPO agent for a ticker into the given env."""
    PPO = _get_ppo()
    champion = db.get_champion_info(ticker, "ppo")
    if not champion:
        return None
    path = Path(champion["file_path"])
    if not path.exists():
        logger.error("PPO champion file not found: %s", path)
        return None
    agent = PPO.load(str(path), env=env)
    logger.info("Loaded PPO champion v%d for %s", champion["version"], ticker)
    return agent


def save_agent(agent, ticker: str, version: int) -> str:
    """Save PPO agent to disk and return the file path."""
    ticker_dir = SAVED_MODELS_DIR / ticker.replace(".", "_")
    ticker_dir.mkdir(parents=True, exist_ok=True)
    path = ticker_dir / f"ppo_v{version}.zip"
    agent.save(str(path))
    logger.info("Saved PPO v%d for %s → %s", version, ticker, path)
    return str(path)


def predict_action(ticker: str, obs: "np.ndarray") -> tuple[int, float]:
    """
    Get the PPO action for a single observation.
    Returns (action, confidence_proxy) where action is 0/1/2.
    confidence_proxy is the max action probability from the policy.
    """
    import numpy as np

    champion = db.get_champion_info(ticker, "ppo")
    if not champion:
        return 0, 0.33   # HOLD with low confidence

    from stable_baselines3 import PPO
    path = Path(champion["file_path"])
    if not path.exists():
        return 0, 0.33

    agent = PPO.load(str(path))
    action, _ = agent.predict(obs, deterministic=True)
    # Approximate confidence: get action probabilities
    try:
        import torch
        obs_tensor = torch.tensor(obs[np.newaxis], dtype=torch.float32)
        with torch.no_grad():
            dist = agent.policy.get_distribution(obs_tensor)
            probs = dist.distribution.probs.numpy()[0]
        confidence = float(probs[int(action)])
    except Exception:
        confidence = 0.6   # fallback if torch introspection fails

    return int(action), confidence
