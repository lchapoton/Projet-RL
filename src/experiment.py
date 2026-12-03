"""Run a full experiment: training on every fold × every seed, evaluation, logging.

    from src.experiment import run_experiment
    res = run_experiment("B1", "DQN", ds, DQNConfig(), total_steps=160_000)
    res.results      # one row per (fold, seed): validation metrics
    res.logs         # training logs per (fold, seed)
    res.agents       # trained agents per (fold, seed)

Each run is appended to results/experiments_log.csv (log_experiment), the model is
saved in models/, and the learning curves in results/runs/<exp_id>_<algo>/
(load_run_logs reads them back). Then compare with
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
    results: pd.DataFrame                              # validation metrics per (fold, seed)
    logs: dict = field(default_factory=dict)           # (fold, seed) -> training logs
    agents: dict = field(default_factory=dict)         # (fold, seed) -> agent
    histories: dict = field(default_factory=dict)      # (fold, seed) -> history of the validation episode

    def summary(self) -> pd.DataFrame:
        cols = ["portfolio_return", "market_return", "excess_return", "sharpe", "max_drawdown", "n_trades"]
        return self.results.groupby("fold")[cols].agg(["mean", "std"])


def _describe_env_kwargs(env_kwargs: dict) -> dict:
    """Readable (JSON) version of the env parameters: a function becomes its name."""
    out = {}
    for k, v in env_kwargs.items():
        out[k] = describe_reward(v) if k == "reward_function" else v
    return out


def _train_one(job: dict) -> dict:
    """One run (fold, seed): training, evaluation on the fold's validation, saving.

    Module-level function so it can run in a separate process.
    Rewards must then be described as ("name", {params}) (see envs.REWARDS).
    """
    import torch
    torch.set_num_threads(1)  # one core per run: we parallelise over runs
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
    """Trains `algo` on every walk-forward fold and every seed, evaluates on the fold's validation.

    ds          : Dataset from src.data.load_dataset (features, normalisation, train_years)
    env_kwargs  : make_env parameters for TRAINING (positions, reward_function,
                  max_episode_duration, windows). Validation always uses the default
                  reward and one full episode, so all runs are compared on the same basis.
    reward_label: readable reward name for the log (otherwise the function name).
    n_jobs      : number of runs in parallel (1 = sequential). In parallel, pass rewards
                  as ("name", {params}), e.g. ("scaled", {"scale": 100}).
    folds       : list of folds to run (e.g. ["fold1"]); None = all n_folds.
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
        print(f"{exp_id} {algo} | {fold_id} seed {seed} | val: return {metrics['portfolio_return']:+.2%} "
              f"(market {metrics['market_return']:+.2%}) | trades {metrics['n_trades']} | "
              f"dominant pos. {metrics['max_position_share']:.0%} | {r['duration'] / 60:.1f} min", flush=True)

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
    """Random, Buy & Hold, Always Out on each fold (exp_id "B0"), to compare with the agents."""
    rows = []
    for k, fold in enumerate(ds.walk_forward(n_folds=n_folds), start=1):
        for name in ("Random", "Buy & Hold", "Always Out"):
            for seed in (random_seeds if name == "Random" else (0,)):
                set_seed(seed)
                agent = all_baselines(seed=seed)[name]
                metrics = compute_metrics(run_episode(agent, make_env(fold.val)))
                log_experiment("B0", name, seed, {"feature_set": "base"}, metrics,
                               split="val", fold=f"fold{k}", notes="naive baseline")
                rows.append({"fold": f"fold{k}", "algo": name, "seed": seed, **metrics})
    return pd.DataFrame(rows)


def load_run_logs(exp_id: str, algo: str) -> dict:
    """Reads back the saved learning curves: {(fold, seed): {"episodes": df, ...}}."""
    run_dir = C.RESULTS_DIR / "runs" / f"{exp_id}_{algo}"
    out = {}
    for path in sorted(run_dir.glob("*.csv")):
        fold, seed, name = path.stem.split("_", 2)
        out.setdefault((fold, int(seed.replace("seed", ""))), {})[name] = pd.read_csv(path)
    return out
