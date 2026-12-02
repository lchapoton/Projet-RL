# Projet Deep RL — Trading BTC/USDT

Projet du cours *Intermediate Deep Learning — Deep Reinforcement Learning* (Léa & Léo).
Un agent de Deep RL choisit toutes les heures une position sur BTC/USDT dans [gym-trading-env](https://gym-trading-env.readthedocs.io/en/latest/).

- **Algorithmes** : DQN (value-based, off-policy) et PPO (actor-critic, on-policy)
- **Train** : 17/08/2025 → 16/07/2026 · **Validation** : 17/07 → 16/08/2026 · **Test (figé)** : 17/08 → 16/09/2026

## Installation

Environnement dédié recommandé (évite les conflits avec les librairies d'Anaconda compilées pour NumPy 1.x) :

```bash
conda create -n projet-rl python=3.12 -y
conda activate projet-rl
pip install -r requirements.txt
python -m ipykernel install --user --name projet-rl --display-name "Python (projet-rl)"
```

Puis, dans VS Code, choisir le kernel **Python (projet-rl)** en haut à droite du notebook.

Au premier lancement, les données sont téléchargées depuis l'API publique Binance (sans clé) et mises en cache dans `data/` (non versionné).

## Organisation

```
src/
  config.py       dates, chemins, frais, positions (valeurs uniques pour tout le projet)
  data.py         téléchargement, features (base / extended), normalisation, split train/val/test
  envs.py         make_env(), make_official_eval_env(), fonctions de reward
  evaluation.py   evaluate_agent (copie exacte du notebook) + métriques + graphiques
  baselines.py    Random, Buy & Hold, Always Out
  utils.py        seeds, journal des expériences (log_experiment, summarize_experiments, fold_table)
  experiment.py   run_experiment : entraîne un algo sur N folds × 3 seeds (en parallèle avec n_jobs)
  plan.py         plan d'expériences de la phase 4 (références R0-R3, expériences E1-E17)
  agents/
    common.py     MLP, copie des observations, évaluation rapide
    dqn.py        DQN (replay buffer, target network, ε-greedy ; option double_dqn)
    ppo.py        PPO (actor-critic, GAE, clipping, entropie ; option pré-entraînement sur l'oracle)
    bc.py         bonus E15 : oracle a posteriori (programmation dynamique) + Behavior Cloning
scripts/
  run_phase4.py       lance des expériences du plan en parallèle (python scripts/run_phase4.py E1 E3)
  build_notebooks.py  régénère les notebooks 04a / 04b
  final_train.py      phase 5 : entraînement final (ensemble 5 seeds) + eval/evaluation_results.csv
notebooks/
  01_data_env.ipynb       données, environnement, baselines naïves
  02_baseline_dqn.ipynb   baseline DQN (B1)
  03_baseline_ppo.ipynb   baseline PPO (B2)
  04a_diagnostic.ipynb    phase 3 : diagnostic des baselines et hypothèses
  04b_experiments.ipynb   phase 4 : résultats des expériences, étape par étape
results/
  experiments_log.csv une ligne par run (exp_id, algo, fold, seed, métriques, config)
  runs/               courbes d'apprentissage de chaque run (load_run_logs)
models/               agents entraînés (.pt, non versionnés)
eval/
  evaluation_results.csv   fichier à rendre
Project_Instruction.ipynb  notebook fourni (non modifié)
DECISIONS.md               journal des décisions : constat -> décision -> pourquoi
```

## Utilisation rapide

```python
from src.data import load_dataset
from src.envs import make_env
from src.evaluation import evaluate
from src.baselines import buy_and_hold

ds = load_dataset(feature_set="base")          # options : "extended", normalize=True, train_years=3
env = make_env(ds.val)
metrics, history = evaluate(buy_and_hold(), env)

# Validation sur 3 mois (walk-forward), voir DECISIONS.md D6
for fold in ds.walk_forward(n_folds=3):
    ...  # entraîner sur fold.train, évaluer sur fold.val
```

Lancer une expérience (exemple : E1, reward ×100 sur PPO) :

```python
from src.experiment import run_experiment
from src.agents.ppo import PPOConfig
from src.envs import make_scaled_reward
from src.utils import fold_table

res = run_experiment("E1", "PPO", ds, PPOConfig(),
                     env_kwargs={"reward_function": make_scaled_reward(100)},
                     reward_label="log_return x100", notes="reward mis à l'échelle")
fold_table("portfolio_return")   # compare E1 à la baseline B2 sur les 3 folds
```

Lancer les expériences de la phase 4 (6 mois de validation × 3 seeds, 7 runs en parallèle) :

```bash
python scripts/run_phase4.py R0                # baselines B1 / B2 sur les 6 folds
python scripts/run_phase4.py E1 E3 E5          # étape 1 (voir src/plan.py)
python scripts/run_phase4.py E10 --algos DQN --jobs 4
```

puis comparer dans `notebooks/04b_experiments.ipynb` (`compare_experiments("R0", ["E1", "E3", "E5"])`).

Entraînement final et fichier de soumission (configuration retenue : PPO R3, voir `DECISIONS.md` D16) :

```bash
python scripts/final_train.py --dry-run   # vérification : train -> validation, ne touche pas au test (~2 min)
python scripts/final_train.py             # train + validation -> test, écrit eval/evaluation_results.csv
```

Les modèles sont dans `models/final/R3_PPO/seed*.pt` (rechargeables avec `EnsembleAgent.load`).

Analyse post-test (après le résultat officiel, voir `DECISIONS.md` D17) : trois scénarios évalués sur un nouveau
test jamais vu (17/09 → 01/12/2026) :

```bash
python scripts/run_phase4.py SA SB SC --seeds 0 1 2 3 4   # validation (6 mois finissant le 17/09/2026)
python scripts/post_test_scenarios.py                      # nouveau test -> eval/post_test/
```

Un agent doit exposer `choose_action_eval(state) -> int` (indice dans `POSITIONS`).

## Règles de travail

- Une branche par tâche (`lea/...`, `leo/...`), merge sur `main` quand le code tourne.
- Vider les outputs des notebooks avant de commit.
- Choisir les modèles sur la **validation** (moyenne des 3 folds walk-forward), jamais sur le test.
- Toute décision ou changement de méthode est noté dans `DECISIONS.md` (constat, décision, pourquoi).
- Chaque run est enregistré avec `src.utils.log_experiment` (3 seeds par configuration).

## Points d'attention

- `import gym_trading_env` transforme **tous les warnings en erreurs** (`warnings.filterwarnings("error")` dans la librairie), ce qui fait planter matplotlib et pandas. `src/envs.py` annule cet effet : importez l'env via `src.envs`, jamais `import gym_trading_env` directement dans un notebook.
- L'env du notebook démarre avec une **position initiale aléatoire** : les épisodes d'évaluation peuvent différer légèrement. `make_env` démarre à 0 par défaut (déterministe) ; `make_official_eval_env` reproduit l'env du notebook.
- `load_dataset(synthetic=True)` génère de fausses données pour tester le code sans internet. Ne jamais l'utiliser pour les résultats.
