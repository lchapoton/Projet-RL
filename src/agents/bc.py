"""Bonus E15 (Session 6, offline RL) : oracle a posteriori + Behavior Cloning.

Idée : le prix ne dépend pas de nos actions. Sur la période d'ENTRAÎNEMENT, on
peut donc calculer par programmation dynamique la suite de positions qui aurait
maximisé le log-rendement, frais compris. Cette suite sert de « démonstrations
d'expert » :

- BCAgent : classifieur supervisé état -> position de l'oracle (Behavior Cloning) ;
- PPO pré-entraîné : l'acteur PPO est d'abord ajusté sur l'oracle, puis entraîné
  normalement par PPO (option `bc_pretrain` de PPOConfig).

Les LABELS utilisent le futur (c'est un oracle), mais les FEATURES restent
causales : l'agent n'apprend qu'à imiter l'oracle à partir de l'information
disponible au moment de décider. Aucune donnée de validation ou de test n'entre
dans le calcul de l'oracle.

Lisser l'oracle : avec les vrais frais (0,01 %), l'oracle change de position
presque toutes les heures pour capter chaque petite variation, ce qui est
impossible à prédire. `cost_mult` multiplie les frais DANS LE CALCUL DE L'ORACLE
seulement : un oracle « cher » ne trade que les mouvements assez grands, ce qui
donne des labels de tendance plus apprenables.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import config as C
from .common import flat_obs, mlp, quick_eval


# =============================================================================
# Oracle
# =============================================================================
def oracle_positions(close: np.ndarray, positions: list, fees: float = C.TRADING_FEES,
                     borrow: float = C.BORROW_INTEREST_RATE, cost_mult: float = 1.0,
                     initial_index: int | None = None) -> np.ndarray:
    """Indices de position optimaux a posteriori, un par pas de décision.

    Au pas t, l'agent choisit la position tenue entre close[t] et close[t+1]
    (même convention que gym-trading-env). Gain en log du pas t pour la position p :
        log(1 + p (R_t - 1) - borrow · (max(p - 1, 0) + max(-p, 0)))
    Coût d'un changement p -> q : log(1 - cost_mult · fees · |q - p|).
    Renvoie un tableau de longueur len(close) - 1.
    """
    pos = np.asarray(positions, dtype=float)
    K = len(pos)
    ratio = close[1:] / close[:-1]                                   # R_t
    T = len(ratio)
    borrow_cost = borrow * (np.maximum(pos - 1, 0) + np.maximum(-pos, 0))
    gain = np.log(np.maximum(1 + np.outer(ratio - 1, pos) - borrow_cost, 1e-12))   # (T, K)
    switch = np.log(np.maximum(1 - cost_mult * fees * np.abs(pos[None, :] - pos[:, None]), 1e-12))  # (K, K)

    value = np.zeros(K)                    # V_{t+1}(position tenue au pas t)
    choice = np.zeros((T, K), dtype=np.int64)
    for t in range(T - 1, -1, -1):
        # total[p_prev, q] = coût de passer de p_prev à q + gain de q au pas t + futur
        total = switch + (gain[t] + value)[None, :]
        choice[t] = total.argmax(axis=1)
        value = total.max(axis=1)

    start = int(np.argmin(np.abs(pos))) if initial_index is None else initial_index  # hors marché
    out, prev = np.zeros(T, dtype=np.int64), start
    for t in range(T):
        prev = out[t] = choice[t, prev]
    return out


def oracle_dataset(df: pd.DataFrame, positions: list, cost_mult: float = 1.0):
    """(observations, actions) pour imiter l'oracle sur `df`.

    On rejoue les actions de l'oracle dans l'env lui-même : les observations sont
    donc exactement celles que l'agent verra (y compris la « position réelle »,
    qui dérive avec le prix car l'env ne rééquilibre pas une position tenue).
    """
    from ..envs import make_env
    # L'env interne ajoute ses colonnes dynamic_feature__* au DataFrame : on les retire.
    df = df[[c for c in df.columns if not c.startswith("dynamic_feature")]]
    actions = oracle_positions(df["close"].to_numpy(float), positions, cost_mult=cost_mult)
    env = make_env(df, positions=positions)
    o, _ = env.reset(seed=0)
    obs, done, truncated, t = [flat_obs(o)], False, False, 0
    while not (done or truncated):
        o, _, done, truncated, _ = env.step(int(actions[t]))
        t += 1
        if not (done or truncated):
            obs.append(flat_obs(o))
    obs = np.array(obs, dtype=np.float32)
    return obs, actions[: len(obs)]


def oracle_stats(df: pd.DataFrame, positions: list, cost_mult: float = 1.0) -> dict:
    actions = oracle_positions(df["close"].to_numpy(float), positions, cost_mult=cost_mult)
    p = np.asarray(positions)[actions]
    return {"cost_mult": cost_mult, "trades": int((np.diff(p) != 0).sum()),
            "distribution": pd.Series(p).value_counts(normalize=True).round(3).sort_index().to_dict()}


# =============================================================================
# Behavior Cloning
# =============================================================================
@dataclass
class BCConfig:
    hidden: tuple = (64, 64)
    lr: float = 1e-3
    batch_size: int = 256
    weight_decay: float = 1e-4
    dropout: float = 0.1
    cost_mult: float = 20.0          # lissage de l'oracle (voir docstring du module)
    class_balance: bool = True       # pondère les classes rares (sinon la position majoritaire domine)


class BCAgent:
    """Classifieur état -> position de l'oracle. Même interface que DQNAgent / PPOAgent.

    `train(env, total_steps)` : total_steps = nombre de mises à jour de gradient.
    """
    algo = "BC"

    def __init__(self, obs_dim: int, n_actions: int, config: BCConfig | None = None, seed: int = 0):
        self.cfg = config or BCConfig()
        self.obs_dim, self.n_actions, self.seed = obs_dim, n_actions, seed
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.net = mlp(obs_dim, n_actions, self.cfg.hidden, dropout=self.cfg.dropout)
        self.optim = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr,
                                      weight_decay=self.cfg.weight_decay)

    @torch.no_grad()
    def choose_action_eval(self, state) -> int:
        self.net.eval()
        return int(self.net(torch.as_tensor(flat_obs(state)).unsqueeze(0)).argmax().item())

    def train(self, env, total_steps: int = 20_000, eval_env=None, eval_every: int = 2_000,
              verbose: bool = False) -> dict[str, pd.DataFrame]:
        base = env.unwrapped
        obs, actions = oracle_dataset(base.df, list(base.positions), self.cfg.cost_mult)
        X, y = torch.as_tensor(obs), torch.as_tensor(actions)
        counts = np.bincount(actions, minlength=self.n_actions).astype(float)
        w = (counts.sum() / np.maximum(counts, 1) / self.n_actions) if self.cfg.class_balance else np.ones(self.n_actions)
        w = torch.as_tensor(np.where(counts > 0, w, 0.0), dtype=torch.float32)
        upd_logs, eval_logs = [], []
        acc = []
        for step in range(1, total_steps + 1):
            idx = torch.as_tensor(self.rng.integers(0, len(X), self.cfg.batch_size))
            self.net.train()
            logits = self.net(X[idx])
            loss = F.cross_entropy(logits, y[idx], weight=w)
            self.optim.zero_grad()
            loss.backward()
            self.optim.step()
            acc.append({"loss": loss.item(), "accuracy": (logits.argmax(1) == y[idx]).float().mean().item()})
            if step % 1_000 == 0:
                upd_logs.append({"step": step, **pd.DataFrame(acc).mean().to_dict()})
                acc = []
            if eval_env is not None and step % eval_every == 0:
                eval_logs.append({"step": step, **quick_eval(self, eval_env)})
        return {"episodes": pd.DataFrame(), "updates": pd.DataFrame(upd_logs), "evals": pd.DataFrame(eval_logs)}

    def save(self, path) -> None:
        torch.save({"config": asdict(self.cfg), "obs_dim": self.obs_dim, "n_actions": self.n_actions,
                    "seed": self.seed, "state_dict": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path) -> "BCAgent":
        ckpt = torch.load(path, weights_only=False)
        cfg = ckpt["config"]
        cfg["hidden"] = tuple(cfg["hidden"])
        agent = cls(ckpt["obs_dim"], ckpt["n_actions"], BCConfig(**cfg), ckpt["seed"])
        agent.net.load_state_dict(ckpt["state_dict"])
        return agent
