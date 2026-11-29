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

import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Callable

import pandas as pd

from . import config as C
from .agents.common import obs_dim
from .agents.dqn import DQNAgent, DQNConfig
from .agents.ppo import PPOAgent, PPOConfig
from .agents.bc import BCAgent, BCConfig
from .baselines import all_baselines
from .envs import describe_reward, make_env
from .evaluation import compute_metrics, run_episode
from .utils import log_experiment, set_seed

AGENTS = {"DQN": (DQNAgent, DQNConfig), "PPO": (PPOAgent, PPOConfig), "BC": (BCAgent, BCConfig)}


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
        out[k] = describe_reward(v) if k == "reward_function" else v
    return out


def _train_one(job: dict) -> dict:
    """Un run (fold, seed) : entraînement, évaluation sur la validation du fold, sauvegarde.

    Fonction de niveau module pour pouvoir tourner dans un processus séparé.
    Les rewards doivent alors être décrits par ("nom", {params}) (voir envs.REWARDS).
    """
    import torch
    torch.set_num_threads(1)  # un cœur par run : on parallélise sur les runs
    AgentCls, _ = AGENTS[job["algo"]]
    set_seed(job["seed"])
    env = make_env(job["train"], **job["env_kwargs"])
    val_env = make_env(job["val"], **job["eval_kwargs"])
    agent = AgentCls(obs_dim(env), env.action_space.n, job["agent_config"], seed=job["seed"])
    t0 = time.time()
    logs = agent.train(env, job["total_steps"], eval_env=val_env, eval_every=job["eval_every"],
                       verbose=job["verbose"])
    duration = time.time() - t0
    hist = run_episode(agent, make_env(job["val"], **job["eval_kwargs"]))
    if job["model_path"] is not None:
        agent.save(job["model_path"])
    return {"fold": job["fold"], "seed": job["seed"], "duration": duration,
            "metrics": compute_metrics(hist), "logs": logs, "hist": hist,
            "agent": agent if job["return_agent"] else None}


def run_experiment(exp_id: str, algo: str, ds, agent_config=None, *,
                   total_steps: int = 160_000,
                   seeds=(0, 1, 2),
                   n_folds: int = 3,
                   env_kwargs: dict | None = None,
                   eval_every: int = 10_000,
                   reward_label: str | None = None,
                   notes: str = "",
                   save_models: bool = True,
                   verbose: bool = False,
                   n_jobs: int = 1,
                   folds: list | None = None) -> ExperimentResult:
    """Entraîne `algo` sur chaque fold walk-forward et chaque seed, évalue sur la validation du fold.

    ds          : Dataset de src.data.load_dataset (features, normalisation, train_years)
    env_kwargs  : paramètres de make_env pour l'ENTRAÎNEMENT (positions, reward_function,
                  max_episode_duration, windows). La validation utilise toujours le reward
                  par défaut et un épisode complet, pour comparer tous les runs sur la même base.
    reward_label: nom lisible du reward pour le journal (sinon le nom de la fonction).
    n_jobs      : nombre de runs en parallèle (1 = séquentiel, comme avant). En parallèle,
                  passer les rewards sous la forme ("nom", {params}), ex. ("scaled", {"scale": 100}).
    folds       : liste des folds à lancer (ex. ["fold1"]) ; None = les n_folds.
    """
    AgentCls, ConfigCls = AGENTS[algo]
    agent_config = agent_config or ConfigCls()
    env_kwargs = dict(env_kwargs or {})
    eval_kwargs = {k: v for k, v in env_kwargs.items() if k in ("positions", "windows")}

    log_config = {
        "agent": asdict(agent_config) if is_dataclass(agent_config) else agent_config,
        "env": _describe_env_kwargs(env_kwargs),
        "reward": reward_label or (describe_reward(env_kwargs["reward_function"])
                                   if "reward_function" in env_kwargs else None),
        "feature_set": ds.feature_set,
        "normalize": ds.normalizer is not None,
        "train_years": ds.train_years,
        "total_steps": total_steps,
    }

    rows, out = [], ExperimentResult(exp_id, algo, pd.DataFrame())
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = C.RESULTS_DIR / "runs" / f"{exp_id}_{algo}"
    run_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for k, fold in enumerate(ds.walk_forward(n_folds=n_folds), start=1):
        fold_id = f"fold{k}"
        if folds is not None and fold_id not in folds:
            continue
        for seed in seeds:
            jobs.append({"algo": algo, "agent_config": agent_config, "fold": fold_id, "seed": seed,
                         "train": fold.train, "val": fold.val, "env_kwargs": env_kwargs,
                         "eval_kwargs": eval_kwargs, "total_steps": total_steps,
                         "eval_every": eval_every, "verbose": verbose and n_jobs == 1,
                         "return_agent": n_jobs == 1,
                         "model_path": (C.MODELS_DIR / f"{exp_id}_{algo}_{fold_id}_seed{seed}.pt")
                         if save_models else None})

    def _collect(r):
        fold_id, seed, metrics = r["fold"], r["seed"], r["metrics"]
        log_experiment(exp_id, algo, seed, log_config, metrics, split="val", fold=fold_id, notes=notes)
        for name, frame in r["logs"].items():
            frame.to_csv(run_dir / f"{fold_id}_seed{seed}_{name}.csv", index=False)
        agent = r["agent"]
        if agent is None and save_models:
            agent = AgentCls.load(C.MODELS_DIR / f"{exp_id}_{algo}_{fold_id}_seed{seed}.pt")
        rows.append({"fold": fold_id, "seed": seed, "train_minutes": r["duration"] / 60, **metrics})
        out.logs[(fold_id, seed)] = r["logs"]
        out.agents[(fold_id, seed)] = agent
        out.histories[(fold_id, seed)] = r["hist"]
        print(f"{exp_id} {algo} | {fold_id} seed {seed} | val : rendement {metrics['portfolio_return']:+.2%} "
              f"(marché {metrics['market_return']:+.2%}) | trades {metrics['n_trades']} | "
              f"pos. dominante {metrics['max_position_share']:.0%} | {r['duration'] / 60:.1f} min", flush=True)

    if n_jobs == 1:
        for job in jobs:
            _collect(_train_one(job))
    else:
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("spawn")) as pool:
            for r in pool.map(_train_one, jobs):
                _collect(r)

    out.results = pd.DataFrame(rows).sort_values(["fold", "seed"]).reset_index(drop=True)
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
