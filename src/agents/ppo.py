"""Proximal Policy Optimization (Sessions 4-5 du cours).

Version « vanilla » = la baseline : actor-critic avec tronc partagé, avantages
GAE (Session 4), objectif clippé, bonus d'entropie, plusieurs epochs de
mini-batches sur chaque rollout (Session 5).

    agent = PPOAgent(obs_dim, n_actions, PPOConfig(), seed=0)
    logs = agent.train(env_train, total_steps=200_000, eval_env=env_val)
    action = agent.choose_action_eval(obs)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .common import flat_obs, mlp, quick_eval


@dataclass
class PPOConfig:
    hidden: tuple = (64, 64)   # tronc partagé actor / critic
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95   # λ du GAE (E13)
    n_steps: int = 2048        # longueur d'un rollout
    n_epochs: int = 10         # passes sur chaque rollout
    batch_size: int = 64       # taille des mini-batches
    clip_eps: float = 0.2      # ε du clipping
    ent_coef: float = 0.01     # bonus d'entropie (E12)
    vf_coef: float = 0.5       # poids de la loss du critic
    max_grad_norm: float = 0.5
    normalize_adv: bool = True
    dropout: float = 0.0       # E14
    bc_pretrain_steps: int = 0  # E15 : pré-entraînement de l'acteur sur l'oracle (0 = non)
    bc_cost_mult: float = 20.0  # lissage de l'oracle (voir agents/bc.py)


class ActorCritic(nn.Module):
    """Tronc commun -> tête actor (logits des actions) + tête critic (V(s))."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: tuple, dropout: float = 0.0):
        super().__init__()
        self.body = mlp(obs_dim, hidden[-1], hidden[:-1], activation=nn.Tanh, dropout=dropout)
        self.body.append(nn.Tanh())
        self.actor = nn.Linear(hidden[-1], n_actions)
        self.critic = nn.Linear(hidden[-1], 1)
        # Initialisation classique de PPO : petite couche de sortie pour l'actor
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)

    def forward(self, x):
        z = self.body(x)
        return self.actor(z), self.critic(z).squeeze(-1)


class PPOAgent:
    algo = "PPO"

    def __init__(self, obs_dim: int, n_actions: int, config: PPOConfig | None = None, seed: int = 0):
        self.cfg = config or PPOConfig()
        self.obs_dim, self.n_actions, self.seed = obs_dim, n_actions, seed
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.net = ActorCritic(obs_dim, n_actions, self.cfg.hidden, self.cfg.dropout)
        self.optim = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr, eps=1e-5)

    # ------------------------------------------------------------------ actions
    @torch.no_grad()
    def policy(self, obs) -> np.ndarray:
        self.net.eval()
        logits, _ = self.net(torch.as_tensor(flat_obs(obs)).unsqueeze(0))
        return torch.softmax(logits, dim=-1).squeeze(0).numpy()

    def choose_action_eval(self, state) -> int:
        """Action la plus probable (déterministe). Utilisée par evaluate_agent."""
        return int(np.argmax(self.policy(state)))

    @torch.no_grad()
    def _sample(self, obs: np.ndarray):
        self.net.eval()
        logits, value = self.net(torch.as_tensor(obs).unsqueeze(0))
        dist = Categorical(logits=logits)
        action = dist.sample()
        return int(action.item()), float(dist.log_prob(action).item()), float(value.item())

    @torch.no_grad()
    def _value(self, obs: np.ndarray) -> float:
        return float(self.net(torch.as_tensor(obs).unsqueeze(0))[1].item())

    # ------------------------------------------------------------------ apprentissage
    def _gae(self, rewards, values, dones, next_values):
        """Generalized Advantage Estimation (Session 4).

        δ_t = r_t + γ V(s_{t+1}) (1 - done_t) - V(s_t)
        A_t = δ_t + γλ (1 - fin_t) A_{t+1}
        `next_values` contient V(s_{t+1}) pour chaque pas, y compris quand
        l'épisode a été tronqué (fin des données) : on bootstrap dans ce cas.
        """
        cfg = self.cfg
        T = len(rewards)
        adv = np.zeros(T, dtype=np.float32)
        last = 0.0
        for t in reversed(range(T)):
            nonterminal = 1.0 - dones[t]          # faillite : pas de bootstrap
            delta = rewards[t] + cfg.gamma * next_values[t] * nonterminal - values[t]
            cont = 0.0 if self._episode_end[t] else 1.0  # on ne propage pas d'un épisode à l'autre
            last = delta + cfg.gamma * cfg.gae_lambda * cont * last
            adv[t] = last
        return adv, adv + values

    def _update(self, obs, actions, old_logp, advantages, returns) -> dict:
        cfg = self.cfg
        obs, actions = torch.as_tensor(obs), torch.as_tensor(actions)
        old_logp, advantages, returns = (torch.as_tensor(x) for x in (old_logp, advantages, returns))
        stats = []
        n = len(obs)
        self.net.train()
        for _ in range(cfg.n_epochs):
            for idx in np.array_split(self.rng.permutation(n), max(1, n // cfg.batch_size)):
                idx = torch.as_tensor(idx)
                logits, v = self.net(obs[idx])
                dist = Categorical(logits=logits)
                logp = dist.log_prob(actions[idx])
                adv = advantages[idx]
                if cfg.normalize_adv:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                ratio = torch.exp(logp - old_logp[idx])
                # Objectif clippé (Session 5) : min(r A, clip(r, 1-ε, 1+ε) A)
                pg_loss = -torch.min(ratio * adv, torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv).mean()
                v_loss = 0.5 * (returns[idx] - v).pow(2).mean()
                entropy = dist.entropy().mean()
                loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy
                self.optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.optim.step()
                with torch.no_grad():
                    approx_kl = (old_logp[idx] - logp).mean().item()
                    clip_frac = ((ratio - 1).abs() > cfg.clip_eps).float().mean().item()
                stats.append({"policy_loss": pg_loss.item(), "value_loss": v_loss.item(),
                              "entropy": entropy.item(), "approx_kl": approx_kl, "clip_frac": clip_frac})
        return pd.DataFrame(stats).mean().to_dict()

    def train(self, env, total_steps: int, eval_env=None, eval_every: int = 10_000,
              verbose: bool = True) -> dict[str, pd.DataFrame]:
        """Entraîne l'agent ; mêmes journaux que DQNAgent.train (+ entropie, KL, clip_frac)."""
        cfg = self.cfg
        ep_logs, upd_logs, eval_logs = [], [], []
        if cfg.bc_pretrain_steps:
            self.pretrain_on_oracle(env, cfg.bc_pretrain_steps)
            if eval_env is not None:
                eval_logs.append({"step": 0, **quick_eval(self, eval_env)})
        obs, _ = env.reset(seed=self.seed)
        obs = flat_obs(obs)
        ep_reward, ep, step, next_eval = 0.0, 0, 0, eval_every

        while step < total_steps:
            n = min(cfg.n_steps, total_steps - step)
            buf_o = np.zeros((n, self.obs_dim), dtype=np.float32)
            buf_a = np.zeros(n, dtype=np.int64)
            buf_logp, buf_r, buf_v, buf_d, buf_nv = (np.zeros(n, dtype=np.float32) for _ in range(5))
            self._episode_end = np.zeros(n, dtype=bool)

            for t in range(n):
                action, logp, value = self._sample(obs)
                next_obs, reward, done, truncated, _ = env.step(action)
                next_obs = flat_obs(next_obs)
                buf_o[t], buf_a[t], buf_logp[t], buf_r[t], buf_v[t], buf_d[t] = obs, action, logp, reward, value, float(done)
                buf_nv[t] = 0.0 if done else self._value(next_obs)
                ep_reward += reward
                step += 1

                if done or truncated:
                    self._episode_end[t] = True
                    h = env.unwrapped.historical_info
                    values, pos = h["portfolio_valuation"].astype(float), h["position"].astype(float)
                    ep += 1
                    ep_logs.append({"episode": ep, "step": step, "total_reward": ep_reward,
                                    "portfolio_return": values[-1] / values[0] - 1,
                                    "n_trades": int((np.diff(pos) != 0).sum()),
                                    "steps": len(values) - 1, "bankrupt": bool(done)})
                    if verbose:
                        e = ep_logs[-1]
                        print(f"[PPO seed={self.seed}] ép {ep:3d} | pas {step:>7,} | "
                              f"reward={e['total_reward']:+.3f} | rendement={e['portfolio_return']:+.1%} | trades={e['n_trades']}")
                    next_obs, _ = env.reset()
                    next_obs, ep_reward = flat_obs(next_obs), 0.0
                obs = next_obs

            adv, ret = self._gae(buf_r, buf_v, buf_d, buf_nv)
            stats = self._update(buf_o, buf_a, buf_logp, adv, ret)
            upd_logs.append({"step": step, **stats})

            if eval_env is not None and step >= next_eval:
                eval_logs.append({"step": step, **quick_eval(self, eval_env)})
                next_eval += eval_every

        return {"episodes": pd.DataFrame(ep_logs), "updates": pd.DataFrame(upd_logs),
                "evals": pd.DataFrame(eval_logs)}

    def pretrain_on_oracle(self, env, steps: int, batch_size: int = 256) -> None:
        """E15 : Behavior Cloning de l'acteur sur l'oracle a posteriori (Session 6).

        Le critic n'est pas touché ; PPO part ensuite d'une politique qui imite
        l'oracle au lieu d'une politique uniforme. Labels calculés sur le train de l'env.
        """
        from .bc import oracle_dataset
        base = env.unwrapped
        obs, actions = oracle_dataset(base.df, list(base.positions), self.cfg.bc_cost_mult)
        X, y = torch.as_tensor(obs), torch.as_tensor(actions)
        counts = np.bincount(actions, minlength=self.n_actions).astype(float)
        w = torch.as_tensor(np.where(counts > 0, counts.sum() / np.maximum(counts, 1) / self.n_actions, 0.0),
                            dtype=torch.float32)
        optim = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        self.net.train()
        for _ in range(steps):
            idx = torch.as_tensor(self.rng.integers(0, len(X), batch_size))
            logits, _ = self.net(X[idx])
            loss = nn.functional.cross_entropy(logits, y[idx], weight=w)
            optim.zero_grad()
            loss.backward()
            optim.step()

    # ------------------------------------------------------------------ sauvegarde
    def save(self, path) -> None:
        torch.save({"config": asdict(self.cfg), "obs_dim": self.obs_dim, "n_actions": self.n_actions,
                    "seed": self.seed, "state_dict": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path) -> "PPOAgent":
        ckpt = torch.load(path, weights_only=False)
        cfg = ckpt["config"]
        cfg["hidden"] = tuple(cfg["hidden"])
        agent = cls(ckpt["obs_dim"], ckpt["n_actions"], PPOConfig(**cfg), ckpt["seed"])
        agent.net.load_state_dict(ckpt["state_dict"])
        return agent
