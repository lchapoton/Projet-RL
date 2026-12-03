"""Small tools: seeds, experiment log, saving."""
from __future__ import annotations

import json
import os
import random
from datetime import datetime

import numpy as np
import pandas as pd

from . import config as C


def set_seed(seed: int) -> None:
    """Sets every source of randomness (Python, NumPy, PyTorch if installed).

    gym-trading-env uses `np.random` (random initial position, start of short
    episodes): `np.random.seed` makes it reproducible.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _jsonable(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def log_experiment(exp_id: str, algo: str, seed: int, config: dict, metrics: dict,
                   split: str = "val", notes: str = "", fold: str = "fold1",
                   path=C.RESULTS_DIR / "experiments_log.csv") -> pd.DataFrame:
    """Adds one row to the shared experiment log (one run = one row).

    exp_id: id in the experiment plan (e.g. "B0" baseline, "E1", "E2"...).
    If the same run (exp_id, algo, seed, split, config) already exists, it is
    replaced: re-running a notebook creates no duplicates.
    fold: walk-forward validation month ("fold1", "fold2", "fold3").
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "exp_id": exp_id,
        "algo": algo,
        "seed": seed,
        "split": split,
        "fold": fold,
        **{k: v for k, v in metrics.items() if not isinstance(v, dict)},
        "position_distribution": json.dumps(_jsonable(metrics.get("position_distribution", {}))),
        "config": json.dumps(_jsonable(config), sort_keys=True),
        "notes": notes,
    }
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        if "fold" not in old.columns:
            old["fold"] = "fold1"
        old["fold"] = old["fold"].fillna("fold1")
        key = ["exp_id", "algo", "seed", "split", "fold", "config"]
        same = (old[key].astype(str) == new[key].astype(str).iloc[0]).all(axis=1)
        new = pd.concat([old[~same], new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def read_log(path=C.RESULTS_DIR / "experiments_log.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    if "fold" not in df.columns:
        df["fold"] = "fold1"
    df["fold"] = df["fold"].fillna("fold1")
    return df.drop_duplicates(subset=["exp_id", "algo", "seed", "split", "fold", "config"], keep="last")


def summarize_experiments(path=C.RESULTS_DIR / "experiments_log.csv",
                          metrics=("portfolio_return", "excess_return", "sharpe", "max_drawdown", "n_trades"),
                          split: str = "val", folds=None) -> pd.DataFrame:
    """Mean ± std per (exp_id, algo), over all seeds and all folds.

    folds: None = every fold present; otherwise a list, e.g. ["fold1"].
    """
    df = read_log(path)
    df = df[df["split"] == split]
    if folds is not None:
        df = df[df["fold"].isin(folds)]
    agg = df.groupby(["exp_id", "algo"])[list(metrics)].agg(["mean", "std"])
    agg["n_runs"] = df.groupby(["exp_id", "algo"]).size()
    agg["folds"] = df.groupby(["exp_id", "algo"])["fold"].apply(lambda f: ",".join(sorted(set(f))))
    return agg


def fold_table(metric: str = "portfolio_return", path=C.RESULTS_DIR / "experiments_log.csv",
               split: str = "val") -> pd.DataFrame:
    """One row per (exp_id, algo), one column per fold (mean over seeds) + overall mean."""
    df = read_log(path)
    df = df[df["split"] == split]
    table = df.pivot_table(index=["exp_id", "algo"], columns="fold", values=metric, aggfunc="mean")
    table["mean"] = table.mean(axis=1)
    return table


def save_json(obj, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(_jsonable(obj), f, indent=2)


def compare_experiments(ref: str, exp_ids, algos=("DQN", "PPO"), metric: str = "portfolio_return",
                        path=C.RESULTS_DIR / "experiments_log.csv", stuck_threshold: float = 0.95,
                        ref_runs: dict | None = None) -> pd.DataFrame:
    """Compares experiments with their reference, run by run (same fold, same seed).

    For each (experiment, algo):
    - mean / std: mean and std of `metric` over all runs (folds × seeds);
    - delta: mean paired gain vs the reference (same fold and same seed);
    - t: delta / standard error of the paired differences. |t| < 1: the difference is
      within seed noise, so we do not treat it as real (plan rule, section 8);
    - win_rate: share of (fold, seed) where the experiment beats the reference;
    - stuck: share of runs stuck on one position (>= 95% of the time, diagnosis D10);
    - sharpe, max_drawdown, n_trades: means.
    ref_runs: {algo: exp_id} if the reference is logged under another name (R0 -> B1/B2).
    """
    df = read_log(path)
    df = df[df["split"] == "val"]
    # If an experiment was re-run with a different config (e.g. new config
    # fields), keep only the config of its most recent run.
    latest = df.sort_values("timestamp").groupby(["exp_id", "algo"])["config"].last()
    df = df[df.apply(lambda r: r["config"] == latest[(r["exp_id"], r["algo"])], axis=1)]
    if "max_position_share" not in df.columns:
        df["max_position_share"] = df["position_distribution"].map(lambda s: max(json.loads(s).values()))
    df["max_position_share"] = df["max_position_share"].fillna(
        df["position_distribution"].map(lambda s: max(json.loads(s).values())))
    ref_runs = ref_runs or {}
    rows = []
    for algo in algos:
        ref_id = ref_runs.get(algo, ref)
        base = df[(df["exp_id"] == ref_id) & (df["algo"] == algo)].set_index(["fold", "seed"])
        for exp_id in [ref_id, *exp_ids]:
            d = df[(df["exp_id"] == exp_id) & (df["algo"] == algo)].set_index(["fold", "seed"])
            if d.empty:
                continue
            common = d.index.intersection(base.index)
            diff = d.loc[common, metric] - base.loc[common, metric]
            se = diff.std() / np.sqrt(len(diff)) if len(diff) > 1 else np.nan
            rows.append({
                "exp_id": exp_id, "algo": algo, "n_runs": len(d),
                "mean": d[metric].mean(), "std": d[metric].std(),
                "delta": diff.mean() if exp_id != ref_id else 0.0,
                "t": diff.mean() / se if exp_id != ref_id and se and se > 0 else np.nan,
                "win_rate": (diff > 0).mean() if exp_id != ref_id else np.nan,
                "sharpe": d["sharpe"].mean(), "max_drawdown": d["max_drawdown"].mean(),
                "n_trades": d["n_trades"].mean(),
                "stuck": (d["max_position_share"] >= stuck_threshold).mean(),
            })
    return pd.DataFrame(rows).set_index(["algo", "exp_id"])
