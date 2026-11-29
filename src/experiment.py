"""Lancer une expérience complète : entraînement sur chaque fold × chaque seed, évaluation, journal.

    from src.experiment import run_experiment
    res = run_experiment("B1", "DQN", ds, DQNConfig(), total_steps=160_000)
    res.results      # une ligne par (fold, seed) : métriques sur la validation
    res.logs         # journaux d'entraînement par (fold, seed)
    res.agents       # agents entraînés par (fold, seed)

Chaque run est ajouté à results/experiments_log.csv (log_experiment) et le
modèle est sauvegardé dans models/, les courbes d'apprentissage dans
results/runs/<exp_id>_<algo>/ (load_run_logs pour les relire). Comparer ensuite avec
src.utils.summarize_experiments() et src.utils.fold_table().
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Callable

import pandas as pd

from . import config as C
from .agents.common import obs_dim
from .agents.dqn import DQNAgent, DQNConfig
from .agents.ppo import PPOAgent, PPOConfig
from .baselines import all_baselines
from .envs import make_env
from .evaluation import compute_metrics, run_episode
from .utils import log_experiment, set_seed

AGENTS = {"DQN": (DQNAgent, DQNConfig), "PPO": (PPOAgent, PPOConfig)}


@dataclass
class ExperimentResult:
    exp_id: str
    algo: str
    results: pd.DataFrame                              # métriques validation par (fold, seed)
    logs: dict = field(default_factory=dict)           # (fold, seed) -> journaux d'entraînement
    agents: dict = field(default_factory=dict)         # (fold, seed) -> agent
    histories: dict = field(default_factory=dict)      # (fold, seed) -> historique de l'épisode de validation

    def summary(self) -> pd.DataFrame:
        cols = ["portfolio_return", "market_return", "excess_return", "sharpe", "max_drawdown", "n_trades"]
        return self.results.groupby("fold")[cols].agg(["mean", "std"])


def _describe_env_kwargs(env_kwargs: dict) -> dict:
    """Version lisible (JSON) des paramètres d'env : une fonction devient son nom."""
    out = {}
    for k, v in env_kwargs.items():
        out[k] = getattr(v, "__name__", None) or getattr(v, "__qualname__", None) if callable(v) else v
    return out


def run_experiment(exp_id: str, algo: str, ds, agent_config=None, *,
                   total_steps: int = 160_000,
                   seeds=(0, 1, 2),
                   n_folds: int = 3,
                   env_kwargs: dict | None = None,
                   eval_every: int = 10_000,
                   reward_label: str | None = None,
                   notes: str = "",
                   save_models: bool = True,
                   verbose: bool = False) -> ExperimentResult:
    """Entraîne `algo` sur chaque fold walk-forward et chaque seed, évalue sur la validation du fold.

    ds          : Dataset de src.data.load_dataset (features, normalisation, train_years)
    env_kwargs  : paramètres de make_env pour l'ENTRAÎNEMENT (positions, reward_function,
                  max_episode_duration, windows). La validation utilise toujours le reward
                  par défaut et un épisode complet, pour comparer tous les runs sur la même base.
    reward_label: nom lisible du reward pour le journal (sinon le nom de la fonction).
    """
    AgentCls, ConfigCls = AGENTS[algo]
    agent_config = agent_config or ConfigCls()
    env_kwargs = dict(env_kwargs or {})
    eval_kwargs = {k: v for k, v in env_kwargs.items() if k in ("positions", "windows")}

    log_config = {
        "agent": asdict(agent_config) if is_dataclass(agent_config) else agent_config,
        "env": _describe_env_kwargs(env_kwargs),
        "reward": reward_label,
        "feature_set": ds.feature_set,
        "normalize": ds.normalizer is not None,
        "train_years": ds.train_years,
        "total_steps": total_steps,
    }

    folds = ds.walk_forward(n_folds=n_folds)
    rows, out = [], ExperimentResult(exp_id, algo, pd.DataFrame())
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for k, fold in enumerate(folds, start=1):
        fold_id = f"fold{k}"
        for seed in seeds:
            set_seed(seed)
            env = make_env(fold.train, **env_kwargs)
            val_env = make_env(fold.val, **eval_kwargs)
            agent = AgentCls(obs_dim(env), env.action_space.n, agent_config, seed=seed)

            t0 = time.time()
            logs = agent.train(env, total_steps, eval_env=val_env, eval_every=eval_every, verbose=verbose)
            duration = time.time() - t0

            hist = run_episode(agent, make_env(fold.val, **eval_kwargs))
            metrics = compute_metrics(hist)
            log_experiment(exp_id, algo, seed, log_config, metrics, split="val", fold=fold_id, notes=notes)
            if save_models:
                agent.save(C.MODELS_DIR / f"{exp_id}_{algo}_{fold_id}_seed{seed}.pt")
            run_dir = C.RESULTS_DIR / "runs" / f"{exp_id}_{algo}"
            run_dir.mkdir(parents=True, exist_ok=True)
            for name, frame in logs.items():
                frame.to_csv(run_dir / f"{fold_id}_seed{seed}_{name}.csv", index=False)

            rows.append({"fold": fold_id, "seed": seed, "train_minutes": duration / 60, **metrics})
            out.logs[(fold_id, seed)] = logs
            out.agents[(fold_id, seed)] = agent
            out.histories[(fold_id, seed)] = hist
            print(f"{exp_id} {algo} | {fold_id} seed {seed} | val : rendement {metrics['portfolio_return']:+.2%} "
                  f"(marché {metrics['market_return']:+.2%}) | trades {metrics['n_trades']} | {duration / 60:.1f} min")

    out.results = pd.DataFrame(rows)
    return out


def run_naive_baselines(ds, n_folds: int = 3, random_seeds=(0, 1, 2)) -> pd.DataFrame:
    """Random, Buy & Hold, Always Out sur chaque fold (exp_id "B0"), pour comparer aux agents."""
    rows = []
    for k, fold in enumerate(ds.walk_forward(n_folds=n_folds), start=1):
        for name in ("Random", "Buy & Hold", "Always Out"):
            for seed in (random_seeds if name == "Random" else (0,)):
                set_seed(seed)
                agent = all_baselines(seed=seed)[name]
                metrics = compute_metrics(run_episode(agent, make_env(fold.val)))
                log_experiment("B0", name, seed, {"feature_set": "base"}, metrics,
                               split="val", fold=f"fold{k}", notes="baseline naïve")
                rows.append({"fold": f"fold{k}", "algo": name, "seed": seed, **metrics})
    return pd.DataFrame(rows)


def load_run_logs(exp_id: str, algo: str) -> dict:
    """Relit les courbes d'apprentissage sauvegardées : {(fold, seed): {"episodes": df, ...}}."""
    run_dir = C.RESULTS_DIR / "runs" / f"{exp_id}_{algo}"
    out = {}
    for path in sorted(run_dir.glob("*.csv")):
        fold, seed, name = path.stem.split("_", 2)
        out.setdefault((fold, int(seed.replace("seed", ""))), {})[name] = pd.read_csv(path)
    return out
