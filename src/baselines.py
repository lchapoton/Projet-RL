"""Agents de référence (pas de RL) : ce que nos agents DRL doivent battre.

Tous exposent `choose_action_eval(state)`, comme demandé par la consigne.
"""
from __future__ import annotations

import numpy as np

from . import config as C


class RandomAgent:
    """Agent du notebook : position tirée au hasard à chaque heure."""

    def __init__(self, n_actions: int = len(C.POSITIONS), seed: int | None = None):
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def choose_action_eval(self, state):
        return int(self.rng.integers(self.n_actions))


class ConstantAgent:
    """Garde toujours la même position (ex. 1 = Buy & Hold, 0 = hors marché)."""

    def __init__(self, position: float, positions: list = C.POSITIONS):
        if position not in positions:
            raise ValueError(f"{position} n'est pas dans {positions}")
        self.action = positions.index(position)

    def choose_action_eval(self, state):
        return self.action


def buy_and_hold(positions: list = C.POSITIONS) -> ConstantAgent:
    return ConstantAgent(1, positions)


def always_out(positions: list = C.POSITIONS) -> ConstantAgent:
    return ConstantAgent(0, positions)


def all_baselines(positions: list = C.POSITIONS, seed: int = 0) -> dict:
    return {
        "Random": RandomAgent(len(positions), seed=seed),
        "Buy & Hold": buy_and_hold(positions),
        "Always Out": always_out(positions),
    }
