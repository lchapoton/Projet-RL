"""Petits outils : seeds, journal des expériences, sauvegarde."""
from __future__ import annotations

import json
import os
import random
from datetime import datetime

import numpy as np
import pandas as pd

from . import config as C


def set_seed(seed: int) -> None:
    """Fixe toutes les sources d'aléatoire (Python, NumPy, PyTorch si installé).

    gym-trading-env utilise `np.random` (position initiale aléatoire, point de
    départ des épisodes courts) : `np.random.seed` le rend reproductible.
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
                   split: str = "val", notes: str = "",
                   path=C.RESULTS_DIR / "experiments_log.csv") -> pd.DataFrame:
    """Ajoute une ligne au journal commun des expériences (un run = une ligne).

    exp_id : identifiant du plan d'expériences (ex. "B0" baseline, "E1", "E2"...).
    Si le même run (exp_id, algo, seed, split, config) existe déjà, il est
    remplacé : relancer un notebook ne crée pas de doublons.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "exp_id": exp_id,
        "algo": algo,
        "seed": seed,
        "split": split,
        **{k: v for k, v in metrics.items() if not isinstance(v, dict)},
        "position_distribution": json.dumps(_jsonable(metrics.get("position_distribution", {}))),
        "config": json.dumps(_jsonable(config), sort_keys=True),
        "notes": notes,
    }
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        key = ["exp_id", "algo", "seed", "split", "config"]
        same = (old[key].astype(str) == new[key].astype(str).iloc[0]).all(axis=1)
        new = pd.concat([old[~same], new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def summarize_experiments(path=C.RESULTS_DIR / "experiments_log.csv",
                          metrics=("portfolio_return", "excess_return", "sharpe", "max_drawdown", "n_trades"),
                          split: str = "val") -> pd.DataFrame:
    """Moyenne ± écart-type par (exp_id, algo) sur les seeds."""
    df = pd.read_csv(path)
    df = df[df["split"] == split]
    agg = df.groupby(["exp_id", "algo"])[list(metrics)].agg(["mean", "std"])
    agg["n_seeds"] = df.groupby(["exp_id", "algo"]).size()
    return agg


def save_json(obj, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(_jsonable(obj), f, indent=2)
