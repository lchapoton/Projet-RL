# Projet Deep RL — Trading BTC/USDT

Projet du cours *Intermediate Deep Learning — Deep Reinforcement Learning* (Léa & Léo).
Un agent de Deep RL choisit toutes les heures une position sur BTC/USDT dans [gym-trading-env](https://gym-trading-env.readthedocs.io/en/latest/).

- **Algorithmes** : DQN (value-based, off-policy) et PPO (actor-critic, on-policy)
- **Train** : 17/08/2025 → 16/07/2026 · **Validation** : 17/07 → 16/08/2026 · **Test (figé)** : 17/08 → 16/09/2026

## Installation

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Au premier lancement, les données sont téléchargées depuis l'API publique Binance (sans clé) et mises en cache dans `data/` (non versionné).

## Organisation

```
src/
  config.py       dates, chemins, frais, positions (valeurs uniques pour tout le projet)
  data.py         téléchargement, features (base / extended), normalisation, split train/val/test
  envs.py         make_env(), make_official_eval_env(), fonctions de reward
  evaluation.py   evaluate_agent (copie exacte du notebook) + métriques + graphiques
  baselines.py    Random, Buy & Hold, Always Out
  utils.py        seeds, journal des expériences
notebooks/
  01_data_env.ipynb   données, environnement, baselines naïves
results/
  experiments_log.csv une ligne par run (exp_id, algo, seed, métriques, config)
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
