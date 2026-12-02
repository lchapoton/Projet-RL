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
                   split: str = "val", notes: str = "", fold: str = "fold1",
                   path=C.RESULTS_DIR / "experiments_log.csv") -> pd.DataFrame:
    """Ajoute une ligne au journal commun des expériences (un run = une ligne).

    exp_id : identifiant du plan d'expériences (ex. "B0" baseline, "E1", "E2"...).
    Si le même run (exp_id, algo, seed, split, config) existe déjà, il est
    remplacé : relancer un notebook ne crée pas de doublons.
    fold : mois de validation du walk-forward ("fold1", "fold2", "fold3").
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
    """Moyenne ± écart-type par (exp_id, algo), sur toutes les seeds et tous les folds.

    folds : None = tous les folds présents ; sinon une liste, ex. ["fold1"].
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
    """Une ligne par (exp_id, algo), une colonne par fold (moyenne sur les seeds) + moyenne."""
    df = read_log(path)
    df = df[df["split"] == split]
    table = df.pivot_table(index=["exp_id", "algo"], columns="fold", values=metric, aggfunc="mean")
    table["moyenne"] = table.mean(axis=1)
    return table


def save_json(obj, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(_jsonable(obj), f, indent=2)


def compare_experiments(ref: str, exp_ids, algos=("DQN", "PPO"), metric: str = "portfolio_return",
                        path=C.RESULTS_DIR / "experiments_log.csv", stuck_threshold: float = 0.95,
                        ref_runs: dict | None = None) -> pd.DataFrame:
    """Compare des expériences à leur référence, run par run (même fold, même seed).

    Pour chaque (expérience, algo) :
    - mean / std : moyenne et écart-type de `metric` sur tous les runs (folds × seeds) ;
    - delta : gain moyen apparié vs la référence (même fold et même seed) ;
    - t : delta / erreur standard des écarts appariés. |t| < 1 : différence dans le bruit
      des seeds, on ne la considère pas comme réelle (règle du plan, section 8) ;
    - win_rate : part des (fold, seed) où l'expérience fait mieux que la référence ;
    - stuck : part des runs bloqués sur une position (≥ 95 % du temps, diagnostic D10) ;
    - sharpe, max_drawdown, n_trades : moyennes.
    ref_runs : {algo: exp_id} si la référence est enregistrée sous un autre nom (R0 -> B1/B2).
    """
    df = read_log(path)
    df = df[df["split"] == "val"]
    # Si une expérience a été relancée avec une config différente (ex. nouveaux champs
    # de config), on ne garde que la config de son run le plus récent.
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
