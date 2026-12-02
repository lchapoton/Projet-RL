"""Plan d'expériences de la phase 4, sous forme de code.

Chaque expérience = UNE modification (`delta`) appliquée à une configuration de
référence (`ref`). Les références évoluent par étapes (voir DECISIONS.md, D12) :

    R0 = baselines B1 (DQN) / B2 (PPO), vanilla du cours
    R1 = R0 + changements gardés à l'étape 1 (E1, E3, E5)
    R2 = R1 + changements gardés à l'étape 2 (état, actions, reward, horizon)
    R3 = R2 + changements gardés à l'étape 3 (spécifiques à chaque algorithme)

Lancer : python scripts/run_phase4.py E1 E3 E5           (voir le script)
Comparer : src.utils.compare_experiments("R0", ["E1", "E3", "E5"])
"""
from __future__ import annotations

import copy

# Une configuration complète : données, environnement d'entraînement, agents, budget.
BASE = {
    "data": {"feature_set": "base", "normalize": False, "train_years": 1, "lags": 0},
    "env": {},             # paramètres de make_env pour l'entraînement (reward, positions, durée)
    "DQN": {},             # surcharges de DQNConfig
    "PPO": {},             # surcharges de PPOConfig
    "BC": {},              # surcharges de BCConfig (bonus E15)
    "total_steps": 160_000,
    "bc_steps": 20_000,    # mises à jour de gradient du Behavior Cloning
}

# Les références sont définies comme une suite de deltas, pour garder la trace
# de ce qui a été ajouté à chaque étape (mises à jour après chaque étape).
REFERENCE_DELTAS = {
    "R0": [],
    # Étape 1 (D13) : E1 et E3 gardés car ils débloquent les agents (stuck 100 % -> 17 % pour
    # DQN avec E1, 89 % -> 11 % pour PPO avec E3) ; E5 rejeté (aucun effet, agents bloqués).
    "R1": [{"env": {"reward_function": ("scaled", {"scale": 100})}}, {"data": {"normalize": True}}],
    # Étape 2 (D14) : les deux algorithmes divergent, la référence devient propre à chacun.
    # PPO : E2 (features multi-horizons, t = 1,9) + E6a (sans levier, t = 1,2).
    # DQN : E7b (pénalité de trading 0,2 ; t = 0,94, Sharpe -0,33 -> 0,71, trades /2), limite assumée.
    "R2": {"PPO": [{"data": {"feature_set": "extended"}}, {"env": {"positions": [-1, 0, 1]}}],
           "DQN": [{"env": {"reward_function": ("turnover", {"scale": 100, "penalty": 0.2})}}],
           "BC": [{"data": {"feature_set": "extended"}}, {"env": {"positions": [-1, 0, 1]}}]},
    # Étape 3 + confirmation sur 5 seeds (D15) : seul le dropout 0,1 survit, pour les deux algos.
    # DQN : +3,5 points, Sharpe 0,33 -> 0,93, trades /2 (C1d vs C0d). PPO : rendement égal,
    # Sharpe 0,82 -> 0,98, trades 92 -> 52 (C1p vs C0p).
    "R3": {"DQN": [{"DQN": {"dropout": 0.1}}], "PPO": [{"PPO": {"dropout": 0.1}}],
           "BC": []},
}

# Identifiants des runs de référence dans le journal (B1/B2 = baselines de la phase 2).
# R3 = configuration exacte de C1d / C1p (mêmes runs, 5 seeds), on ne la relance pas.
REFERENCE_RUNS = {"R0": {"DQN": "B1", "PPO": "B2"}, "R3": {"DQN": "C1d", "PPO": "C1p"}}

BOTH = ("DQN", "PPO")

# Fenêtre de l'analyse post-test (D17) : nouveau test 17/09 -> 01/12/2026, jamais vu.
POST_TEST = {"test_start": "2026-09-17", "test_end": "2026-12-01"}

EXPERIMENTS = {
    # ---------------------------------------------------------------- étape 1 (vs R0)
    "E1": dict(ref="R0", algos=BOTH,
               delta={"env": {"reward_function": ("scaled", {"scale": 100})}},
               label="Reward ×100",
               hypothesis="Loss ~3e-5 et Q ~0,09 : signal trop faible pour les gradients (H1)"),
    "E3": dict(ref="R0", algos=BOTH,
               delta={"data": {"normalize": True}},
               label="Features z-score (stats du train)",
               hypothesis="open/high/low ≈ 1,00 ± 0,004 : quasi constantes pour le réseau (H2)"),
    "E5": dict(ref="R0", algos=BOTH,
               delta={"env": {"max_episode_duration": 720}},
               label="Épisodes de 720 h, départ aléatoire",
               hypothesis="Un épisode = 1 an : peu d'épisodes, départ toujours identique (H3)"),

    # ---------------------------------------------------------------- étape 2 (vs R1)
    "E2": dict(ref="R1", algos=BOTH,
               delta={"data": {"feature_set": "extended"}},
               label="Features multi-horizons (tendance, volatilité, RSI, MACD, calendrier)",
               hypothesis="État = 1 heure de prix : aucune information de tendance (H4)"),
    "E4a": dict(ref="R1", algos=BOTH, delta={"data": {"lags": 12}},
                label="Mémoire : 12 h de features décalées",
                hypothesis="Pas de mémoire du passé (H4)"),
    "E4b": dict(ref="R1", algos=BOTH, delta={"data": {"lags": 24}},
                label="Mémoire : 24 h de features décalées",
                hypothesis="Pas de mémoire du passé (H4)"),
    "E6a": dict(ref="R1", algos=BOTH, delta={"env": {"positions": [-1, 0, 1]}},
                label="Positions [-1, 0, 1] (sans levier)",
                hypothesis="Levier ×2 : double les pertes et les frais (H5)"),
    "E6b": dict(ref="R1", algos=BOTH, delta={"env": {"positions": [0, 1]}},
                label="Positions [0, 1] (long only)",
                hypothesis="Le short appris sur un train baissier est dangereux en hausse (H5, H6)"),
    "E7a": dict(ref="R1", algos=BOTH,
                delta={"env": {"reward_function": ("turnover", {"scale": 100, "penalty": 0.05})}},
                label="Pénalité de changement de position 0,05",
                hypothesis="Pendant l'entraînement : 1 100 à 4 900 trades/an, frais élevés"),
    "E7b": dict(ref="R1", algos=BOTH,
                delta={"env": {"reward_function": ("turnover", {"scale": 100, "penalty": 0.2})}},
                label="Pénalité de changement de position 0,2",
                hypothesis="Idem, pénalité plus forte"),
    "E8a": dict(ref="R1", algos=BOTH,
                delta={"env": {"reward_function": ("drawdown", {"scale": 100, "weight": 0.01})}},
                label="Reward pénalisé par le drawdown",
                hypothesis="Rendements volatils, gros drawdowns"),
    "E8b": dict(ref="R1", algos=BOTH,
                delta={"env": {"reward_function": ("variance", {"scale": 100, "weight": 0.1})}},
                label="Reward moyenne-variance (r − 0,1 r²)",
                hypothesis="Rendements volatils, levier"),
    "E9a": dict(ref="R1", algos=BOTH, delta={"DQN": {"gamma": 0.9}, "PPO": {"gamma": 0.9}},
                label="γ = 0,9", hypothesis="Horizon effectif 100 h trop long pour un signal horaire"),
    "E9b": dict(ref="R1", algos=BOTH, delta={"DQN": {"gamma": 0.95}, "PPO": {"gamma": 0.95}},
                label="γ = 0,95", hypothesis="Idem"),
    "E5r": dict(ref="R1", algos=BOTH, delta={"env": {"max_episode_duration": 720}},
                label="Épisodes de 720 h (re-testé sur R1)",
                hypothesis="E5 sans effet sur R0 car agents bloqués ; utile une fois l'agent réactif ?"),
    "E16": dict(ref="R1", algos=BOTH, delta={"data": {"train_years": 3}},
                label="3 ans de train au lieu d'1",
                hypothesis="Train = une seule année de baisse : biais short (H6)"),

    # ---------------------------------------------------------------- étape 3 (vs R2)
    "E10": dict(ref="R2", algos=("DQN",), delta={"DQN": {"double_dqn": True}},
                label="Double DQN", hypothesis="Sur-estimation des Q-values (max sur du bruit)"),
    "E11": dict(ref="R2", algos=("DQN",), delta={"DQN": {"prioritized": True}},
                label="Prioritized Experience Replay",
                hypothesis="Les grosses variations, rares, sont mal apprises"),
    "E10E11": dict(ref="R2", algos=("DQN",), delta={"DQN": {"double_dqn": True, "prioritized": True}},
                   label="Double DQN + PER", hypothesis="Effets complémentaires ?"),
    "E12a": dict(ref="R2", algos=("PPO",), delta={"PPO": {"ent_coef": 0.0}},
                 label="Entropie 0", hypothesis="Rôle de l'exploration"),
    "E12b": dict(ref="R2", algos=("PPO",), delta={"PPO": {"ent_coef": 0.05}},
                 label="Entropie 0,05", hypothesis="Politique qui converge trop vite vers une action"),
    "E13a": dict(ref="R2", algos=("PPO",), delta={"PPO": {"gae_lambda": 0.9}},
                 label="GAE λ = 0,9", hypothesis="Avantages trop bruités"),
    "E13b": dict(ref="R2", algos=("PPO",), delta={"PPO": {"gae_lambda": 0.99}},
                 label="GAE λ = 0,99", hypothesis="Biais du critic"),
    "E14a": dict(ref="R2", algos=BOTH, delta={"DQN": {"hidden": (128, 128)}, "PPO": {"hidden": (128, 128)}},
                 label="Réseau 2×128", hypothesis="Sous-apprentissage"),
    "E14b": dict(ref="R2", algos=BOTH,
                 delta={"DQN": {"hidden": (256, 256, 256)}, "PPO": {"hidden": (256, 256, 256)}},
                 label="Réseau 3×256", hypothesis="Sous-apprentissage"),
    "E14c": dict(ref="R2", algos=BOTH, delta={"DQN": {"dropout": 0.1}, "PPO": {"dropout": 0.1}},
                 label="Dropout 0,1", hypothesis="Sur-apprentissage du train"),
    "E17a": dict(ref="R2", algos=("PPO",), delta={"PPO": {"clip_eps": 0.1}},
                 label="Clip ε = 0,1", hypothesis="Mises à jour trop grosses, instabilité"),
    "E17b": dict(ref="R2", algos=("PPO",), delta={"PPO": {"n_steps": 4096}},
                 label="Rollouts de 4 096 pas", hypothesis="Avantages bruités sur des rollouts courts"),

    # ---------------------------------------------------------------- bonus (Session 6)
    "E15a": dict(ref="R2", algos=("BC",), delta={},
                 label="Behavior Cloning de l'oracle a posteriori",
                 hypothesis="Signal trop faible pour l'exploration seule : imiter un expert"),
    "E15b": dict(ref="R2", algos=("PPO",), delta={"PPO": {"bc_pretrain_steps": 3000}},
                 label="PPO dont l'acteur est pré-entraîné sur l'oracle",
                 hypothesis="Partir d'une politique informée plutôt qu'uniforme"),

    # ---------------------------------------------------------------- confirmation de R3 (5 seeds, D15)
    # Candidats issus de l'étape 3, relancés sur 5 seeds x 6 folds (30 runs) avec des
    # identifiants neufs pour ne pas mélanger avec les runs à 3 seeds.
    # Constat qui motive C3p/C4p : R2 PPO (E2 + E6a) = +1,0 % alors que E2 seul = +5,9 % :
    # les deux changements ne s'additionnent pas.
    "C0p": dict(ref="R2", algos=("PPO",), delta={}, label="R2 PPO (témoin, 5 seeds)", hypothesis="Témoin"),
    "C1p": dict(ref="R2", algos=("PPO",), delta={"PPO": {"dropout": 0.1}},
                label="R2 + dropout 0,1", hypothesis="E14c : seul changement à t > 1 sans hausse des trades"),
    "C2p": dict(ref="R2", algos=("PPO",), delta={"PPO": {"dropout": 0.1, "hidden": (256, 256, 256)}},
                label="R2 + dropout 0,1 + réseau 3×256", hypothesis="E14c + E14b (t = 1,0)"),
    "C3p": dict(ref="R1", algos=("PPO",), delta={"data": {"feature_set": "extended"}, "PPO": {"dropout": 0.1}},
                label="E2 seul (levier gardé) + dropout 0,1", hypothesis="E6a nuit une fois E2 ajouté ?"),
    "C4p": dict(ref="R1", algos=("PPO",), delta={"data": {"feature_set": "extended"}},
                label="E2 seul (témoin, 5 seeds)", hypothesis="Témoin de C3p"),
    "C0d": dict(ref="R2", algos=("DQN",), delta={}, label="R2 DQN (témoin, 5 seeds)", hypothesis="Témoin"),
    "C1d": dict(ref="R2", algos=("DQN",), delta={"DQN": {"dropout": 0.1}},
                label="R2 DQN + dropout 0,1", hypothesis="E14c : Sharpe 0,71 -> 0,95, trades /2, mais t = 0,4"),

    # ---------------------------------------------------------------- analyse post-test (D17)
    # Fait APRÈS l'évaluation officielle (−17,5 % contre +21,1 %), donc hors protocole de sélection.
    # Tout est décalé d'un mois : les 6 mois de validation finissent le 17/09/2026 (le mois de test
    # officiel, en hausse, devient le fold 1) et un nouveau test jamais vu sert d'évaluation :
    # 17/09 -> 01/12/2026. Les trois scénarios sont fixés avant de lancer quoi que ce soit.
    "SA": dict(ref="R3", algos=("PPO",), delta={"data": POST_TEST},
               label="A : R3 PPO, 1 an de train (même recette, décalée)", hypothesis="Témoin"),
    "SB": dict(ref="R3", algos=("PPO",), delta={"data": {**POST_TEST, "train_years": 2}},
               label="B : R3 PPO, 2 ans de train (hausses, stagnations, baisses)",
               hypothesis="1 an = −35 %, que des baisses ; 2 ans = +32 %, 10 mois en hausse, 8 plats, 6 en baisse (D5)"),
    "SC": dict(ref="R3", algos=("PPO",), delta={"data": {**POST_TEST, "train_years": 2}, "env": {"positions": [0, 1]}},
               label="C : B + long only [0, 1]",
               hypothesis="Le short appris sur des baisses coûte cher quand le marché monte (H5, E6b)"),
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
    """Configuration complète d'une référence pour un algo (R0 = BASE, puis deltas cumulés).

    Une étape peut définir ses deltas pour tous les algos (liste) ou par algo (dict).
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
