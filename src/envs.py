"""Création des environnements gym-trading-env et fonctions de reward.

    from src.envs import make_env
    env = make_env(ds.train, max_episode_duration=720)   # entraînement
    env = make_env(ds.val)                                # validation
    env = make_official_eval_env(ds.test)                 # rendu final

Note : importer gym_trading_env transforme TOUS les warnings Python en erreurs
(`warnings.filterwarnings("error")` dans la librairie). Ce module annule cet
effet ; il faut donc importer gym_trading_env via `src.envs`, pas directement.
"""
from __future__ import annotations

from typing import Callable

import warnings

import gymnasium as gym

# gym_trading_env exécute `warnings.filterwarnings("error")` à l'import, ce qui
# transforme n'importe quel warning (matplotlib, pandas...) en erreur.
# On sauvegarde les filtres avant l'import et on les restaure juste après.
_saved_filters = warnings.filters[:]
import gym_trading_env  # noqa: E402,F401  (enregistre "TradingEnv" dans gymnasium)
warnings.filters[:] = _saved_filters

import numpy as np
import pandas as pd

from . import config as C


def prepare_env_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Copie du notebook : l'env stocke les dates sans fuseau horaire."""
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index, utc=True).tz_localize(None)
    if "date_close" in frame.columns:
        frame["date_close"] = pd.to_datetime(frame["date_close"], utc=True).dt.tz_localize(None)
    return frame


# =============================================================================
# Rewards
# =============================================================================
# Une fonction de reward reçoit l'objet `history` de l'env et renvoie un float.
# history["portfolio_valuation", -1] = valeur actuelle, -2 = valeur précédente.

def log_return_reward(history) -> float:
    """Reward par défaut du notebook : ln(p_t / p_{t-1})."""
    return float(np.log(history["portfolio_valuation", -1] / history["portfolio_valuation", -2]))


def make_scaled_reward(scale: float = 100.0) -> Callable:
    """Log-return multiplié par `scale` (expérience E1 : signal trop petit)."""
    def reward(history) -> float:
        return scale * log_return_reward(history)
    return reward


def make_turnover_penalty_reward(scale: float = 100.0, penalty: float = 0.05) -> Callable:
    """Log-return mis à l'échelle, moins une pénalité à chaque changement de position (E7)."""
    def reward(history) -> float:
        r = scale * log_return_reward(history)
        if history["position", -1] != history["position", -2]:
            r -= penalty
        return r
    return reward


def make_drawdown_penalty_reward(scale: float = 100.0, weight: float = 0.01) -> Callable:
    """Log-return mis à l'échelle, moins une pénalité proportionnelle au drawdown courant (E8)."""
    state = {"peak": None}

    def reward(history) -> float:
        value = history["portfolio_valuation", -1]
        if len(history) <= 2 or state["peak"] is None:  # nouvel épisode
            state["peak"] = history["portfolio_valuation", 0]
        state["peak"] = max(state["peak"], value)
        drawdown = 1 - value / state["peak"]
        return scale * log_return_reward(history) - weight * scale * drawdown
    return reward


def make_variance_penalty_reward(scale: float = 100.0, weight: float = 0.1) -> Callable:
    """Reward ajusté du risque (E8 bis) : r - weight * r², avec r le log-rendement ×scale.

    Version pas-à-pas d'un critère moyenne-variance : pénalise les grosses
    variations de valeur (dans les deux sens), donc le levier et les shorts volatils.
    """
    def reward(history) -> float:
        r = scale * log_return_reward(history)
        return r - weight * r * r
    return reward


# Registre : permet de décrire un reward par (nom, paramètres), ce qui est
# sérialisable (lancement en parallèle, journal des expériences).
REWARDS = {
    "log_return": lambda: log_return_reward,
    "scaled": make_scaled_reward,
    "turnover": make_turnover_penalty_reward,
    "drawdown": make_drawdown_penalty_reward,
    "variance": make_variance_penalty_reward,
}


def resolve_reward(spec) -> Callable:
    """Callable -> inchangé ; "nom" ou ("nom", {params}) -> fonction de reward du registre."""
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
# Environnements
# =============================================================================
def make_env(df: pd.DataFrame,
             positions: list = C.POSITIONS,
             reward_function: Callable = log_return_reward,
             max_episode_duration="max",
             windows: int | None = None,
             initial_position=0,
             verbose: int = 0,
             name: str = "BTCUSD"):
    """Environnement avec les frais du notebook.

    - max_episode_duration="max" : un épisode parcourt tout le DataFrame.
      Un entier (ex. 720 = 1 mois) donne des épisodes courts à départ aléatoire.
    - initial_position=0 : on démarre hors marché (déterministe). L'env du
      notebook utilise "random" ; c'est ce que fait make_official_eval_env.
    - verbose=0 : n'affiche pas les métriques à chaque fin d'épisode.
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
    """Env de test configuré exactement comme dans le notebook fourni.

    Seuls `positions` (autorisé par la consigne) et `windows` (si l'agent a été
    entraîné avec) peuvent changer. Reward par défaut, position initiale aléatoire.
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
