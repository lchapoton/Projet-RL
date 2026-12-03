"""Building blocks shared by the agents: MLP network, observation conversion, evaluation during training."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def mlp(in_dim: int, out_dim: int, hidden: tuple = (64, 64), activation=nn.ReLU,
        dropout: float = 0.0) -> nn.Sequential:
    """Simple multilayer perceptron: in -> hidden... -> out (optional dropout, E14)."""
    layers, last = [], in_dim
    for h in hidden:
        layers += [nn.Linear(last, h), activation()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


def flat_obs(obs) -> np.ndarray:
    """COPIES and flattens the observation (flattening matters if the env uses `windows`).

    The copy is essential: gym-trading-env returns a view on its internal
    `_obs_array`, which it rewrites (dynamic features) at every episode.
    Storing the view in a replay buffer would corrupt old transitions.
    """
    return np.array(obs, dtype=np.float32, copy=True).reshape(-1)


def obs_dim(env) -> int:
    return int(np.prod(env.observation_space.shape))


def quick_eval(agent, env) -> dict:
    """One full episode in evaluation (greedy) mode: return and number of trades.

    Used to track validation performance during training.
    """
    obs, _ = env.reset(seed=0)
    done = truncated = False
    while not (done or truncated):
        obs, _, done, truncated, _ = env.step(agent.choose_action_eval(obs))
    h = env.unwrapped.historical_info
    values = h["portfolio_valuation"].astype(float)
    positions = h["position"].astype(float)
    return {
        "val_return": float(values[-1] / values[0] - 1),
        "val_trades": int((np.diff(positions) != 0).sum()),
    }
