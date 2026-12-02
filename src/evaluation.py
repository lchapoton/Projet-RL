"""Évaluation : fonction officielle du notebook + métriques et graphiques maison.

- `evaluate_agent` : COPIE EXACTE du notebook. C'est elle qui produit le CSV
  à rendre ; ne pas la modifier.
- `run_episode` / `compute_metrics` / `evaluate` : nos outils pour comparer
  les modèles sur la validation (Sharpe, drawdown, nombre de trades...).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import config as C


# =============================================================================
# 1. Fonction officielle (copie exacte du notebook fourni)
# =============================================================================
def evaluate_agent(agent, env, num_episodes=10, max_steps=None, render=False, csv_path="evaluation_results.csv", renderer_logs_dir="render_logs"):
    """
    Evaluate the agent on the environment for a number of episodes.
    """

    results = []
    for ep in range(num_episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        step = 0
        reward_total = 0.0
        while not done and not truncated:
            action = agent.choose_action_eval(obs)
            obs, reward, done, truncated, info = env.step(action)
            reward_total += reward
            step += 1
            if (max_steps is not None) and (step >= max_steps):
                break

        # Get metrics from the environment
        metrics = env.get_metrics()
        # Transform metrics
        # Assume metrics contain keys "Portfolio Return" and "Market Return" as strings like "45.24%"
        port_ret = float(metrics["Portfolio Return"].strip('%')) / 100.0
        market_ret = float(metrics["Market Return"].strip('%')) / 100.0

        results.append({
            "episode": ep+1,
            "portfolio_return": port_ret,
            "market_return": market_ret,
            "excess_return": port_ret - market_ret,
            "steps": step,
            "total_reward": reward_total,
        })
        if render:
            print(f"Eval Episode {ep+1}: Total Reward: {reward_total:.2f}, Portfolio Return: {port_ret:.2%}, Market Return: {market_ret:.2%}, Excess Return: {(port_ret - market_ret):.2%}, Steps: {step}")
            time.sleep(1)  # Pause between episodes in case the execution is too fast and files are not saved properly
            env.save_for_render(dir = renderer_logs_dir)

    df_results = pd.DataFrame(results)

    df_results.to_csv(csv_path, index=False)
    print(f"Saved submission to {csv_path}")

    return df_results


# =============================================================================
# 2. Nos outils d'analyse
# =============================================================================
def run_episode(agent, env, seed: int | None = None) -> pd.DataFrame:
    """Joue un épisode complet avec `choose_action_eval` et renvoie l'historique.

    Colonnes : date, close, position, portfolio_valuation, reward.
    """
    obs, info = env.reset(seed=seed)
    done = truncated = False
    while not (done or truncated):
        action = agent.choose_action_eval(obs)
        obs, reward, done, truncated, info = env.step(action)

    h = env.unwrapped.historical_info
    return pd.DataFrame({
        "date": pd.to_datetime(h["date"]),
        "close": h["data_close"].astype(float),
        "position": h["position"].astype(float),
        "portfolio_valuation": h["portfolio_valuation"].astype(float),
        "reward": h["reward"].astype(float),
    }).set_index("date")


def compute_metrics(hist: pd.DataFrame) -> dict:
    """Métriques de performance à partir de l'historique d'un épisode."""
    value = hist["portfolio_valuation"]
    close = hist["close"]
    log_ret = np.log(value / value.shift(1)).dropna()

    portfolio_return = value.iloc[-1] / value.iloc[0] - 1
    market_return = close.iloc[-1] / close.iloc[0] - 1
    std = log_ret.std()
    sharpe = log_ret.mean() / std * np.sqrt(C.HOURS_PER_YEAR) if std > 0 else 0.0
    max_drawdown = (1 - value / value.cummax()).max()

    pos = hist["position"]
    changes = pos.diff().fillna(0) != 0
    distribution = pos.value_counts(normalize=True).sort_index()

    return {
        "portfolio_return": portfolio_return,
        "market_return": market_return,
        "excess_return": portfolio_return - market_return,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "n_trades": int(changes.sum()),
        "turnover": float(pos.diff().abs().sum()),
        "total_reward": float(hist["reward"].sum()),
        "steps": len(hist) - 1,
        # Part du temps passée dans la position la plus fréquente : ≥ 0,95 = agent
        # « bloqué » sur une position fixe (diagnostic D10), sa décision ne dépend pas du marché.
        "max_position_share": float(distribution.max()),
        "position_distribution": {float(k): round(float(v), 3) for k, v in distribution.items()},
    }


def evaluate(agent, env, seed: int | None = None) -> tuple[dict, pd.DataFrame]:
    """Raccourci : un épisode -> (métriques, historique)."""
    hist = run_episode(agent, env, seed=seed)
    return compute_metrics(hist), hist


def metrics_table(results: dict[str, dict]) -> pd.DataFrame:
    """{nom: métriques} -> tableau lisible pour comparer plusieurs agents."""
    df = pd.DataFrame(results).T
    order = ["portfolio_return", "market_return", "excess_return", "sharpe",
             "max_drawdown", "n_trades", "turnover", "total_reward", "steps",
             "position_distribution"]
    return df[[c for c in order if c in df.columns]]


def plot_equity(histories: dict[str, pd.DataFrame], title: str = "Valeur du portefeuille", ax=None):
    """Courbes de valeur du portefeuille (base 1) de plusieurs agents + le marché."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(11, 4))
    first = next(iter(histories.values()))
    ax.plot(first.index, first["close"] / first["close"].iloc[0],
            color="black", lw=1.2, ls="--", label="Marché (BTC)")
    for name, hist in histories.items():
        v = hist["portfolio_valuation"]
        ax.plot(hist.index, v / v.iloc[0], lw=1.2, label=name)
    ax.axhline(1.0, color="grey", lw=0.6)
    ax.set_title(title)
    ax.set_ylabel("Valeur (base 1)")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
    return ax


def plot_positions(hist: pd.DataFrame, title: str = "Positions prises", ax=None):
    """Prix + positions de l'agent au cours du temps."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(11, 3))
    ax.plot(hist.index, hist["close"], color="black", lw=0.8)
    ax.set_ylabel("Prix BTC")
    ax2 = ax.twinx()
    ax2.step(hist.index, hist["position"], where="post", color="tab:orange", lw=0.8)
    ax2.set_ylabel("Position")
    ax.set_title(title)
    return ax
