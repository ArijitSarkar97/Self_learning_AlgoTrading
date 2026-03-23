"""
Custom Gymnasium trading environment for intraday NSE stocks.

Observation : last OBS_WINDOW bars of normalised features (flat vector)
Actions     : 0=HOLD, 1=BUY, 2=SELL
Reward      : bar return (%), penalised for excessive trading
Episode     : ~1 trading day of 15m bars (26 bars) to full dataset
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

from config.settings import RL_TRANSACTION_COST, RL_STOP_LOSS_PCT
from config.logging_config import get_logger
from data.features.indicators import get_feature_columns
from sklearn.preprocessing import MinMaxScaler

logger = get_logger(__name__)

OBS_WINDOW = 30   # bars of history in each observation


class TradingEnv(gym.Env):
    """
    Intraday trading environment.

    The agent starts with a cash portfolio of 1.0 (normalised).
    It can hold at most one position at a time.
    """

    metadata = {"render_modes": []}

    def __init__(self, df: pd.DataFrame, initial_balance: float = 1.0):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.initial_balance = initial_balance

        feat_cols = get_feature_columns()
        self.feat_cols = [c for c in feat_cols if c in df.columns]
        self.n_features = len(self.feat_cols)

        # Normalise features once for the episode
        raw = self.df[self.feat_cols].values.astype(np.float32)
        raw = np.nan_to_num(raw, nan=0.0)
        self._scaler = MinMaxScaler()
        self._scaled = self._scaler.fit_transform(raw)

        # Action: 0=HOLD, 1=BUY, 2=SELL
        self.action_space = spaces.Discrete(3)

        # Observation: OBS_WINDOW bars × n_features + 2 portfolio features
        obs_dim = OBS_WINDOW * self.n_features + 2  # +2: position_flag, unrealised_pnl
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self._reset_state()

    def _reset_state(self) -> None:
        self.current_step = OBS_WINDOW
        self.balance = self.initial_balance
        self.position = 0       # 0=flat, 1=long
        self.entry_price = 0.0
        self.done = False
        self.total_trades = 0

    def _get_observation(self) -> np.ndarray:
        window = self._scaled[self.current_step - OBS_WINDOW : self.current_step]
        flat = window.flatten()
        unrealised = 0.0
        if self.position == 1:
            current_price = float(self.df["close"].iloc[self.current_step])
            unrealised = (current_price - self.entry_price) / self.entry_price
        extra = np.array([float(self.position), unrealised], dtype=np.float32)
        return np.concatenate([flat, extra])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # Random start within the data so the agent sees varied market conditions
        max_start = max(OBS_WINDOW, len(self.df) - 26 * 5)  # at least 5 days of bars
        self.current_step = self.np_random.integers(OBS_WINDOW, max_start)
        self.balance = self.initial_balance
        self.position = 0
        self.entry_price = 0.0
        self.done = False
        self.total_trades = 0
        return self._get_observation(), {}

    def step(self, action: int):
        if self.done:
            raise RuntimeError("step() called on done environment. Call reset() first.")

        prev_price = float(self.df["close"].iloc[self.current_step - 1])
        current_price = float(self.df["close"].iloc[self.current_step])
        bar_return = (current_price - prev_price) / (prev_price + 1e-8)

        reward = 0.0
        transaction_cost = 0.0

        # Execute action
        if action == 1 and self.position == 0:   # BUY (open long)
            self.position = 1
            self.entry_price = current_price
            transaction_cost = RL_TRANSACTION_COST
            self.total_trades += 1

        elif action == 2 and self.position == 1:  # SELL (close long)
            pnl = (current_price - self.entry_price) / (self.entry_price + 1e-8)
            reward += pnl
            self.balance *= (1 + pnl - RL_TRANSACTION_COST)
            self.position = 0
            self.entry_price = 0.0
            transaction_cost = RL_TRANSACTION_COST
            self.total_trades += 1

        # If long, accrue bar return
        if self.position == 1:
            reward += bar_return

        # Penalise transaction cost
        reward -= transaction_cost

        # Stop episode if portfolio collapses
        if self.balance < self.initial_balance * (1 - RL_STOP_LOSS_PCT):
            self.done = True
            reward -= 0.5   # penalty for blowing up

        self.current_step += 1
        if self.current_step >= len(self.df) - 1:
            self.done = True
            # Force close any open position at episode end
            if self.position == 1:
                pnl = (current_price - self.entry_price) / (self.entry_price + 1e-8)
                reward += pnl - RL_TRANSACTION_COST
                self.balance *= (1 + pnl - RL_TRANSACTION_COST)
                self.position = 0

        obs = self._get_observation()
        info = {
            "balance": self.balance,
            "position": self.position,
            "total_trades": self.total_trades,
            "step": self.current_step,
        }
        return obs, float(reward), self.done, False, info

    def render(self):
        pass  # Terminal rendering not implemented
