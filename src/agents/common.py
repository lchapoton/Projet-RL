"""Briques communes aux agents : réseau MLP, conversion d'observations, évaluation en cours d'entraînement."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def mlp(in_dim: int, out_dim: int, hidden: tuple = (64, 64), activation=nn.ReLU,
        dropout: float = 0.0) -> nn.Sequential:
    """Perceptron multicouche simple : in -> hidden... -> out (dropout optionnel, E14)."""
    layers, last = [], in_dim
    for h in hidden:
        layers += [nn.Linear(last, h), activation()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


def flat_obs(obs) -> np.ndarray:
    """COPIE et aplatit l'observation (aplatir sert si l'env est créé avec `windows`).

    La copie est indispensable : gym-trading-env renvoie une vue sur son tableau
    interne `_obs_array`, qu'il réécrit (features dynamiques) à chaque épisode.
    Stocker la vue dans un replay buffer corromprait les anciennes transitions.
    """
    return np.array(obs, dtype=np.float32, copy=True).reshape(-1)


def obs_dim(env) -> int:
    return int(np.prod(env.observation_space.shape))


def quick_eval(agent, env) -> dict:
    """Un épisode complet en mode évaluation (greedy) : rendement et nombre de trades.

    Sert à tracer la performance sur la validation pendant l'entraînement.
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
