"""gym-trading-env environment creation and reward functions.

    from src.envs import make_env
    env = make_env(ds.train, max_episode_duration=720)   # training
    env = make_env(ds.val)                                # validation
    env = make_official_eval_env(ds.test)                 # final submission

Note: importing gym_trading_env turns ALL Python warnings into errors
(`warnings.filterwarnings("error")` inside the library). This module undoes
that effect, so always import gym_trading_env through `src.envs`, never directly.
"""
from __future__ import annotations

from typing import Callable

import warnings

import gymnasium as gym

# gym_trading_env runs `warnings.filterwarnings("error")` on import, which turns
# any warning (matplotlib, pandas...) into an error.
# We save the filters before the import and restore them right after.
_saved_filters = warnings.filters[:]
import gym_trading_env  # noqa: E402,F401  (registers "TradingEnv" in gymnasium)
warnings.filters[:] = _saved_filters

import numpy as np
import pandas as pd

from . import config as C


def prepare_env_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Copied from the notebook: the env stores dates without a time zone."""
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index, utc=True).tz_localize(None)
    if "date_close" in frame.columns:
        frame["date_close"] = pd.to_datetime(frame["date_close"], utc=True).dt.tz_localize(None)
    return frame


# =============================================================================
# Rewards
# =============================================================================
# A reward function receives the env's `history` object and returns a float.
# history["portfolio_valuation", -1] = current value, -2 = previous value.

def log_return_reward(history) -> float:
    """Default reward of the notebook: ln(p_t / p_{t-1})."""
    return float(np.log(history["portfolio_valuation", -1] / history["portfolio_valuation", -2]))


def make_scaled_reward(scale: float = 100.0) -> Callable:
    """Log return multiplied by `scale` (experiment E1: signal too small)."""
    def reward(history) -> float:
        return scale * log_return_reward(history)
    return reward


def make_turnover_penalty_reward(scale: float = 100.0, penalty: float = 0.05) -> Callable:
    """Scaled log return, minus a penalty at each change of position (E7)."""
    def reward(history) -> float:
        r = scale * log_return_reward(history)
        if history["position", -1] != history["position", -2]:
            r -= penalty
        return r
    return reward


def make_drawdown_penalty_reward(scale: float = 100.0, weight: float = 0.01) -> Callable:
    """Scaled log return, minus a penalty proportional to the current drawdown (E8)."""
    state = {"peak": None}

    def reward(history) -> float:
        value = history["portfolio_valuation", -1]
        if len(history) <= 2 or state["peak"] is None:  # new episode
            state["peak"] = history["portfolio_valuation", 0]
        state["peak"] = max(state["peak"], value)
        drawdown = 1 - value / state["peak"]
        return scale * log_return_reward(history) - weight * scale * drawdown
    return reward


def make_variance_penalty_reward(scale: float = 100.0, weight: float = 0.1) -> Callable:
    """Risk-adjusted reward (E8b): r - weight * r², with r the log return ×scale.

    Step-by-step version of a mean-variance criterion: penalises large changes
    in value (in both directions), hence leverage and volatile shorts.
    """
    def reward(history) -> float:
        r = scale * log_return_reward(history)
        return r - weight * r * r
    return reward


# Registry: describes a reward as (name, parameters), which is serialisable
# (parallel runs, experiment log).
REWARDS = {
    "log_return": lambda: log_return_reward,
    "scaled": make_scaled_reward,
    "turnover": make_turnover_penalty_reward,
    "drawdown": make_drawdown_penalty_reward,
    "variance": make_variance_penalty_reward,
}


def resolve_reward(spec) -> Callable:
    """Callable -> unchanged; "name" or ("name", {params}) -> reward function from the registry."""
    if callable(spec):
        return spec
    name, kwargs = (spec, {}) if isinstance(spec, str) else spec
    return REWARDS[name](**kwargs)


def describe_reward(spec) -> str:
    if callable(spec):
        return getattr(spec, "__name__", "custom")
    name, kwargs = (spec, {}) if isinstance(spec, str) else spec
    return name + ("(" + ", ".join(f"{k}={v}" for k, v in kwargs.items()) + ")" if kwargs else "")


# =============================================================================
# Environments
# =============================================================================
def make_env(df: pd.DataFrame,
             positions: list = C.POSITIONS,
             reward_function: Callable = log_return_reward,
             max_episode_duration="max",
             windows: int | None = None,
             initial_position=0,
             verbose: int = 0,
             name: str = "BTCUSD"):
    """Environment with the notebook's fees.

    - max_episode_duration="max": one episode covers the whole DataFrame.
      An integer (e.g. 720 = 1 month) gives short episodes with a random start.
    - initial_position=0: start out of the market (deterministic). The
      notebook's env uses "random"; make_official_eval_env does the same.
    - verbose=0: do not print metrics at the end of each episode.
    """
    return gym.make(
        "TradingEnv",
        name=name,
        df=prepare_env_data(df),
        positions=positions,
        reward_function=resolve_reward(reward_function),
        trading_fees=C.TRADING_FEES,
        borrow_interest_rate=C.BORROW_INTEREST_RATE,
        max_episode_duration=max_episode_duration,
        windows=windows,
        initial_position=initial_position,
        verbose=verbose,
        disable_env_checker=True,
    )


def make_official_eval_env(df_test: pd.DataFrame, positions: list = C.POSITIONS,
                           windows: int | None = None):
    """Test env configured exactly as in the provided notebook.

    Only `positions` (allowed by the assignment) and `windows` (if the agent was
    trained with it) may change. Default reward, random initial position.
    """
    return gym.make(
        "TradingEnv",
        name="BTCUSD",
        df=prepare_env_data(df_test),
        positions=positions,
        trading_fees=C.TRADING_FEES,
        borrow_interest_rate=C.BORROW_INTEREST_RATE,
        windows=windows,
    )
