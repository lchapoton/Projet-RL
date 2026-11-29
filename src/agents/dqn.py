"""Deep Q-Network (Sessions 1-2 du cours).

Version « vanilla » = la baseline : Q-network MLP, experience replay,
target network synchronisé périodiquement, ε-greedy avec décroissance linéaire.
Option `double_dqn` prête pour l'expérience E10.

    agent = DQNAgent(obs_dim, n_actions, DQNConfig(), seed=0)
    logs = agent.train(env_train, total_steps=100_000, eval_env=env_val)
    action = agent.choose_action_eval(obs)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import flat_obs, mlp, quick_eval


@dataclass
class DQNConfig:
    hidden: tuple = (64, 64)        # taille du Q-network
    lr: float = 1e-3                # Adam
    gamma: float = 0.99             # facteur d'actualisation
    buffer_size: int = 50_000       # taille du replay buffer
    batch_size: int = 64
    learning_starts: int = 1_000    # pas aléatoires avant la 1re mise à jour
    train_freq: int = 1             # une mise à jour tous les `train_freq` pas
    target_update: int = 1_000      # synchronisation du target network (en mises à jour)
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_fraction: float = 0.5       # part des pas pendant laquelle ε décroît
    loss: str = "mse"               # "mse" (cours) ou "huber"
    grad_clip: float | None = 10.0
    double_dqn: bool = False        # E10


class ReplayBuffer:
    """Buffer circulaire de transitions (s, a, r, s', done)."""

    def __init__(self, size: int, obs_dim: int, rng: np.random.Generator):
        self.size, self.rng = size, rng
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.actions = np.zeros(size, dtype=np.int64)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.dones = np.zeros(size, dtype=np.float32)
        self.ptr, self.full = 0, False

    def add(self, o, a, r, o2, done):
        i = self.ptr
        self.obs[i], self.actions[i], self.rewards[i], self.next_obs[i], self.dones[i] = o, a, r, o2, done
        self.ptr = (i + 1) % self.size
        self.full = self.full or self.ptr == 0

    def __len__(self):
        return self.size if self.full else self.ptr

    def sample(self, batch_size: int):
        idx = self.rng.integers(0, len(self), size=batch_size)
        return (self.obs[idx], self.actions[idx], self.rewards[idx], self.next_obs[idx], self.dones[idx])


class DQNAgent:
    algo = "DQN"

    def __init__(self, obs_dim: int, n_actions: int, config: DQNConfig | None = None, seed: int = 0):
        self.cfg = config or DQNConfig()
        self.obs_dim, self.n_actions, self.seed = obs_dim, n_actions, seed
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.q = mlp(obs_dim, n_actions, self.cfg.hidden)
        self.q_target = mlp(obs_dim, n_actions, self.cfg.hidden)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.eval()
        self.optim = torch.optim.Adam(self.q.parameters(), lr=self.cfg.lr)

    # ------------------------------------------------------------------ actions
    @torch.no_grad()
    def q_values(self, obs) -> np.ndarray:
        x = torch.as_tensor(flat_obs(obs)).unsqueeze(0)
        return self.q(x).squeeze(0).numpy()

    def choose_action_eval(self, state) -> int:
        """Action greedy (argmax Q), sans exploration. Utilisée par evaluate_agent."""
        return int(np.argmax(self.q_values(state)))

    def epsilon(self, step: int, total_steps: int) -> float:
        frac = min(1.0, step / max(1, self.cfg.eps_fraction * total_steps))
        return self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

    def act(self, obs, eps: float) -> int:
        if self.rng.random() < eps:
            return int(self.rng.integers(self.n_actions))
        return self.choose_action_eval(obs)

    # ------------------------------------------------------------------ apprentissage
    def update(self, batch) -> dict:
        o, a, r, o2, d = (torch.as_tensor(x) for x in batch)
        q_sa = self.q(o).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if self.cfg.double_dqn:
                # Double DQN : le réseau online choisit, le target évalue (Session 2)
                a2 = self.q(o2).argmax(dim=1, keepdim=True)
                q_next = self.q_target(o2).gather(1, a2).squeeze(1)
            else:
                q_next = self.q_target(o2).max(dim=1).values
            target = r + self.cfg.gamma * (1.0 - d) * q_next
        loss = F.mse_loss(q_sa, target) if self.cfg.loss == "mse" else F.smooth_l1_loss(q_sa, target)
        self.optim.zero_grad()
        loss.backward()
        if self.cfg.grad_clip:
            nn.utils.clip_grad_norm_(self.q.parameters(), self.cfg.grad_clip)
        self.optim.step()
        return {"loss": loss.item(), "q_mean": q_sa.mean().item()}

    def train(self, env, total_steps: int, eval_env=None, eval_every: int = 10_000,
              verbose: bool = True) -> dict[str, pd.DataFrame]:
        """Entraîne l'agent et renvoie les journaux d'entraînement.

        Renvoie {"episodes": ..., "updates": ..., "evals": ...} :
        - episodes : reward total, rendement du portefeuille, ε, trades par épisode
        - updates  : loss et Q moyen (moyennés tous les 1 000 pas)
        - evals    : rendement sur `eval_env` (validation) tous les `eval_every` pas
        """
        cfg = self.cfg
        buffer = ReplayBuffer(cfg.buffer_size, self.obs_dim, self.rng)
        ep_logs, upd_logs, eval_logs, upd_acc = [], [], [], []
        obs, _ = env.reset(seed=self.seed)
        obs = flat_obs(obs)
        ep_reward, n_updates, ep = 0.0, 0, 0

        for step in range(1, total_steps + 1):
            eps = self.epsilon(step, total_steps)
            action = self.act(obs, eps) if step > cfg.learning_starts else int(self.rng.integers(self.n_actions))
            next_obs, reward, done, truncated, _ = env.step(action)
            next_obs = flat_obs(next_obs)
            # Seule une vraie fin (faillite) coupe le bootstrap ; la fin des données (truncated) non.
            buffer.add(obs, action, reward, next_obs, float(done))
            obs, ep_reward = next_obs, ep_reward + reward

            if step > cfg.learning_starts and step % cfg.train_freq == 0:
                upd_acc.append(self.update(buffer.sample(cfg.batch_size)))
                n_updates += 1
                if n_updates % cfg.target_update == 0:
                    self.q_target.load_state_dict(self.q.state_dict())

            if step % 1_000 == 0 and upd_acc:
                upd_logs.append({"step": step, "eps": eps,
                                 **pd.DataFrame(upd_acc).mean().to_dict()})
                upd_acc = []

            if done or truncated:
                h = env.unwrapped.historical_info
                values, pos = h["portfolio_valuation"].astype(float), h["position"].astype(float)
                ep += 1
                ep_logs.append({"episode": ep, "step": step, "total_reward": ep_reward,
                                "portfolio_return": values[-1] / values[0] - 1,
                                "n_trades": int((np.diff(pos) != 0).sum()),
                                "steps": len(values) - 1, "eps": eps, "bankrupt": bool(done)})
                if verbose:
                    e = ep_logs[-1]
                    print(f"[DQN seed={self.seed}] ép {ep:3d} | pas {step:>7,} | ε={eps:.2f} | "
                          f"reward={e['total_reward']:+.3f} | rendement={e['portfolio_return']:+.1%} | trades={e['n_trades']}")
                obs, _ = env.reset()
                obs, ep_reward = flat_obs(obs), 0.0

            if eval_env is not None and step % eval_every == 0:
                eval_logs.append({"step": step, **quick_eval(self, eval_env)})

        return {"episodes": pd.DataFrame(ep_logs), "updates": pd.DataFrame(upd_logs),
                "evals": pd.DataFrame(eval_logs)}

    # ------------------------------------------------------------------ sauvegarde
    def save(self, path) -> None:
        torch.save({"config": asdict(self.cfg), "obs_dim": self.obs_dim, "n_actions": self.n_actions,
                    "seed": self.seed, "state_dict": self.q.state_dict()}, path)

    @classmethod
    def load(cls, path) -> "DQNAgent":
        ckpt = torch.load(path, weights_only=False)
        cfg = ckpt["config"]
        cfg["hidden"] = tuple(cfg["hidden"])
        agent = cls(ckpt["obs_dim"], ckpt["n_actions"], DQNConfig(**cfg), ckpt["seed"])
        agent.q.load_state_dict(ckpt["state_dict"])
        agent.q_target.load_state_dict(ckpt["state_dict"])
        return agent
