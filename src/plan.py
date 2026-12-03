"""Phase 4 experiment plan, as code.

Each experiment = ONE change (`delta`) applied to a reference configuration
(`ref`). References evolve step by step (see DECISIONS.md, D12):

    R0 = baselines B1 (DQN) / B2 (PPO), course vanilla versions
    R1 = R0 + changes kept at step 1 (E1, E3, E5)
    R2 = R1 + changes kept at step 2 (state, actions, reward, horizon)
    R3 = R2 + changes kept at step 3 (specific to each algorithm)

Run:     python scripts/run_phase4.py E1 E3 E5           (see the script)
Compare: src.utils.compare_experiments("R0", ["E1", "E3", "E5"])
"""
from __future__ import annotations

import copy

# A full configuration: data, training environment, agents, budget.
BASE = {
    "data": {"feature_set": "base", "normalize": False, "train_years": 1, "lags": 0},
    "env": {},             # make_env parameters for training (reward, positions, duration)
    "DQN": {},             # DQNConfig overrides
    "PPO": {},             # PPOConfig overrides
    "BC": {},              # BCConfig overrides (bonus E15)
    "total_steps": 160_000,
    "bc_steps": 20_000,    # Behavior Cloning gradient updates
}

# References are defined as a sequence of deltas, to keep track of what was
# added at each step (updated after each step).
REFERENCE_DELTAS = {
    "R0": [],
    # Step 1 (D13): E1 and E3 kept because they unstick the agents (stuck 100% -> 17% for
    # DQN with E1, 89% -> 11% for PPO with E3); E5 rejected (no effect, agents stuck).
    "R1": [{"env": {"reward_function": ("scaled", {"scale": 100})}}, {"data": {"normalize": True}}],
    # Step 2 (D14): the two algorithms diverge, so each gets its own reference.
    # PPO: E2 (multi-horizon features, t = 1.9) + E6a (no leverage, t = 1.2).
    # DQN: E7b (trading penalty 0.2; t = 0.94, Sharpe -0.33 -> 0.71, trades /2), accepted as borderline.
    "R2": {"PPO": [{"data": {"feature_set": "extended"}}, {"env": {"positions": [-1, 0, 1]}}],
           "DQN": [{"env": {"reward_function": ("turnover", {"scale": 100, "penalty": 0.2})}}],
           "BC": [{"data": {"feature_set": "extended"}}, {"env": {"positions": [-1, 0, 1]}}]},
    # Step 3 + confirmation on 5 seeds (D15): only dropout 0.1 survives, for both algorithms.
    # DQN: +3.5 points, Sharpe 0.33 -> 0.93, trades /2 (C1d vs C0d). PPO: same return,
    # Sharpe 0.82 -> 0.98, trades 92 -> 52 (C1p vs C0p).
    "R3": {"DQN": [{"DQN": {"dropout": 0.1}}], "PPO": [{"PPO": {"dropout": 0.1}}],
           "BC": []},
}

# Ids of the reference runs in the log (B1/B2 = phase 2 baselines).
# R3 = exact configuration of C1d / C1p (same runs, 5 seeds), not re-run.
REFERENCE_RUNS = {"R0": {"DQN": "B1", "PPO": "B2"}, "R3": {"DQN": "C1d", "PPO": "C1p"}}

BOTH = ("DQN", "PPO")

# Post-test analysis window (D17): new test 17/09 -> 01/12/2026, never seen.
POST_TEST = {"test_start": "2026-09-17", "test_end": "2026-12-01"}

EXPERIMENTS = {
    # ---------------------------------------------------------------- step 1 (vs R0)
    "E1": dict(ref="R0", algos=BOTH,
               delta={"env": {"reward_function": ("scaled", {"scale": 100})}},
               label="Reward ×100",
               hypothesis="Loss ~3e-5 and Q ~0.09: signal too weak for the gradients (H1)"),
    "E3": dict(ref="R0", algos=BOTH,
               delta={"data": {"normalize": True}},
               label="Features z-score (train statistics)",
               hypothesis="open/high/low ≈ 1.00 ± 0.004: almost constant for the network (H2)"),
    "E5": dict(ref="R0", algos=BOTH,
               delta={"env": {"max_episode_duration": 720}},
               label="720-hour episodes, random start",
               hypothesis="One episode = 1 year: few episodes, always the same start (H3)"),

    # ---------------------------------------------------------------- step 2 (vs R1)
    "E2": dict(ref="R1", algos=BOTH,
               delta={"data": {"feature_set": "extended"}},
               label="Multi-horizon features (trend, volatility, RSI, MACD, calendar)",
               hypothesis="State = 1 hour of prices: no trend information (H4)"),
    "E4a": dict(ref="R1", algos=BOTH, delta={"data": {"lags": 12}},
                label="Memory: 12 h of lagged features",
                hypothesis="No memory of the past (H4)"),
    "E4b": dict(ref="R1", algos=BOTH, delta={"data": {"lags": 24}},
                label="Memory: 24 h of lagged features",
                hypothesis="No memory of the past (H4)"),
    "E6a": dict(ref="R1", algos=BOTH, delta={"env": {"positions": [-1, 0, 1]}},
                label="Positions [-1, 0, 1] (no leverage)",
                hypothesis="2x leverage: doubles losses and fees (H5)"),
    "E6b": dict(ref="R1", algos=BOTH, delta={"env": {"positions": [0, 1]}},
                label="Positions [0, 1] (long only)",
                hypothesis="Shorting learned on a bearish train set is dangerous in a rally (H5, H6)"),
    "E7a": dict(ref="R1", algos=BOTH,
                delta={"env": {"reward_function": ("turnover", {"scale": 100, "penalty": 0.05})}},
                label="Position-change penalty 0.05",
                hypothesis="During training: 1,100 to 4,900 trades/year, high fees"),
    "E7b": dict(ref="R1", algos=BOTH,
                delta={"env": {"reward_function": ("turnover", {"scale": 100, "penalty": 0.2})}},
                label="Position-change penalty 0.2",
                hypothesis="Same, stronger penalty"),
    "E8a": dict(ref="R1", algos=BOTH,
                delta={"env": {"reward_function": ("drawdown", {"scale": 100, "weight": 0.01})}},
                label="Drawdown-penalised reward",
                hypothesis="Volatile returns, large drawdowns"),
    "E8b": dict(ref="R1", algos=BOTH,
                delta={"env": {"reward_function": ("variance", {"scale": 100, "weight": 0.1})}},
                label="Mean-variance reward (r − 0.1 r²)",
                hypothesis="Volatile returns, leverage"),
    "E9a": dict(ref="R1", algos=BOTH, delta={"DQN": {"gamma": 0.9}, "PPO": {"gamma": 0.9}},
                label="γ = 0.9", hypothesis="Effective horizon of 100 h too long for an hourly signal"),
    "E9b": dict(ref="R1", algos=BOTH, delta={"DQN": {"gamma": 0.95}, "PPO": {"gamma": 0.95}},
                label="γ = 0.95", hypothesis="Same"),
    "E5r": dict(ref="R1", algos=BOTH, delta={"env": {"max_episode_duration": 720}},
                label="720-hour episodes (re-tested on R1)",
                hypothesis="E5 had no effect on R0 because agents were stuck; useful once the agent reacts?"),
    "E16": dict(ref="R1", algos=BOTH, delta={"data": {"train_years": 3}},
                label="3 years of training instead of 1",
                hypothesis="Train = a single bear year: short bias (H6)"),

    # ---------------------------------------------------------------- step 3 (vs R2)
    "E10": dict(ref="R2", algos=("DQN",), delta={"DQN": {"double_dqn": True}},
                label="Double DQN", hypothesis="Q-value over-estimation (max over noise)"),
    "E11": dict(ref="R2", algos=("DQN",), delta={"DQN": {"prioritized": True}},
                label="Prioritized Experience Replay",
                hypothesis="Large, rare moves are poorly learned"),
    "E10E11": dict(ref="R2", algos=("DQN",), delta={"DQN": {"double_dqn": True, "prioritized": True}},
                   label="Double DQN + PER", hypothesis="Complementary effects?"),
    "E12a": dict(ref="R2", algos=("PPO",), delta={"PPO": {"ent_coef": 0.0}},
                 label="Entropy 0", hypothesis="Role of exploration"),
    "E12b": dict(ref="R2", algos=("PPO",), delta={"PPO": {"ent_coef": 0.05}},
                 label="Entropy 0.05", hypothesis="Policy converging too fast to one action"),
    "E13a": dict(ref="R2", algos=("PPO",), delta={"PPO": {"gae_lambda": 0.9}},
                 label="GAE λ = 0.9", hypothesis="Advantages too noisy"),
    "E13b": dict(ref="R2", algos=("PPO",), delta={"PPO": {"gae_lambda": 0.99}},
                 label="GAE λ = 0.99", hypothesis="Critic bias"),
    "E14a": dict(ref="R2", algos=BOTH, delta={"DQN": {"hidden": (128, 128)}, "PPO": {"hidden": (128, 128)}},
                 label="Network 2×128", hypothesis="Underfitting"),
    "E14b": dict(ref="R2", algos=BOTH,
                 delta={"DQN": {"hidden": (256, 256, 256)}, "PPO": {"hidden": (256, 256, 256)}},
                 label="Network 3×256", hypothesis="Underfitting"),
    "E14c": dict(ref="R2", algos=BOTH, delta={"DQN": {"dropout": 0.1}, "PPO": {"dropout": 0.1}},
                 label="Dropout 0.1", hypothesis="Overfitting the training set"),
    "E17a": dict(ref="R2", algos=("PPO",), delta={"PPO": {"clip_eps": 0.1}},
                 label="Clip ε = 0.1", hypothesis="Updates too large, instability"),
    "E17b": dict(ref="R2", algos=("PPO",), delta={"PPO": {"n_steps": 4096}},
                 label="Rollouts of 4,096 steps", hypothesis="Noisy advantages on short rollouts"),

    # ---------------------------------------------------------------- bonus (Session 6)
    "E15a": dict(ref="R2", algos=("BC",), delta={},
                 label="Behavior Cloning of the hindsight oracle",
                 hypothesis="Signal too weak for exploration alone: imitate an expert"),
    "E15b": dict(ref="R2", algos=("PPO",), delta={"PPO": {"bc_pretrain_steps": 3000}},
                 label="PPO with the actor pre-trained on the oracle",
                 hypothesis="Start from an informed policy rather than a uniform one"),

    # ---------------------------------------------------------------- confirmation of R3 (5 seeds, D15)
    # Step 3 candidates, re-run on 5 seeds x 6 folds (30 runs) with new ids so they
    # are not mixed with the 3-seed runs.
    # Finding behind C3p/C4p: R2 PPO (E2 + E6a) = +1.0% while E2 alone = +5.9%:
    # the two changes do not add up.
    "C0p": dict(ref="R2", algos=("PPO",), delta={}, label="R2 PPO (control, 5 seeds)", hypothesis="Control"),
    "C1p": dict(ref="R2", algos=("PPO",), delta={"PPO": {"dropout": 0.1}},
                label="R2 + dropout 0.1", hypothesis="E14c: only change with t > 1 and no increase in trades"),
    "C2p": dict(ref="R2", algos=("PPO",), delta={"PPO": {"dropout": 0.1, "hidden": (256, 256, 256)}},
                label="R2 + dropout 0.1 + network 3×256", hypothesis="E14c + E14b (t = 1.0)"),
    "C3p": dict(ref="R1", algos=("PPO",), delta={"data": {"feature_set": "extended"}, "PPO": {"dropout": 0.1}},
                label="E2 only (leverage kept) + dropout 0.1", hypothesis="Does E6a hurt once E2 is added?"),
    "C4p": dict(ref="R1", algos=("PPO",), delta={"data": {"feature_set": "extended"}},
                label="E2 only (control, 5 seeds)", hypothesis="Control for C3p"),
    "C0d": dict(ref="R2", algos=("DQN",), delta={}, label="R2 DQN (control, 5 seeds)", hypothesis="Control"),
    "C1d": dict(ref="R2", algos=("DQN",), delta={"DQN": {"dropout": 0.1}},
                label="R2 DQN + dropout 0.1", hypothesis="E14c: Sharpe 0.71 -> 0.95, trades /2, but t = 0.4"),

    # ---------------------------------------------------------------- post-test analysis (D17)
    # Done AFTER the official evaluation (−17.5% vs +21.1%), so outside the selection protocol.
    # Everything is shifted by one month: the 6 validation months end on 17/09/2026 (the official,
    # rising test month becomes fold 1) and a new, never-seen test is used for evaluation:
    # 17/09 -> 01/12/2026. The three scenarios were fixed before running anything.
    "SA": dict(ref="R3", algos=("PPO",), delta={"data": POST_TEST},
               label="A: R3 PPO, 1 year of training (same recipe, shifted)", hypothesis="Control"),
    "SB": dict(ref="R3", algos=("PPO",), delta={"data": {**POST_TEST, "train_years": 2}},
               label="B: R3 PPO, 2 years of training (rises, flat periods, falls)",
               hypothesis="1 year = −35%, only falls; 2 years = +32%, 10 rising months, 8 flat, 6 falling (D5)"),
    "SC": dict(ref="R3", algos=("PPO",), delta={"data": {**POST_TEST, "train_years": 2}, "env": {"positions": [0, 1]}},
               label="C: B + long only [0, 1]",
               hypothesis="Shorting learned in falls is costly when the market rises (H5, E6b)"),
}


def _merge(cfg: dict, delta: dict) -> dict:
    out = copy.deepcopy(cfg)
    for key, val in delta.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = {**out[key], **copy.deepcopy(val)}
        else:
            out[key] = copy.deepcopy(val)
    return out


def reference_config(ref: str, algo: str | None = None) -> dict:
    """Full configuration of a reference for one algo (R0 = BASE, then cumulative deltas).

    A step can define its deltas for all algos (list) or per algo (dict).
    """
    order = list(REFERENCE_DELTAS)
    cfg = copy.deepcopy(BASE)
    for name in order[: order.index(ref) + 1]:
        deltas = REFERENCE_DELTAS[name]
        if isinstance(deltas, dict):
            deltas = deltas.get(algo, [])
        for delta in deltas:
            cfg = _merge(cfg, delta)
    return cfg


def experiment_config(exp_id: str, algo: str | None = None) -> dict:
    exp = EXPERIMENTS[exp_id]
    return _merge(reference_config(exp["ref"], algo), exp["delta"])
