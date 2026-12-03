# Deep RL Project — BTC/USDT Trading

Project for the course *Intermediate Deep Learning — Deep Reinforcement Learning* (Léa & Léo).
A Deep RL agent chooses a position on BTC/USDT every hour in [gym-trading-env](https://gym-trading-env.readthedocs.io/en/latest/).

- **Algorithms**: DQN (value-based, off-policy) and PPO (actor-critic, on-policy), implemented in PyTorch
- **Train**: 17/08/2025 → 16/07/2026 · **Validation**: 17/07 → 16/08/2026 (+ walk-forward over 6 months) · **Test (fixed)**: 17/08 → 16/09/2026

## Results at a glance

| | Validation (6 months, mean per month) | Official test (17/08 → 16/09/2026) |
| --- | --- | --- |
| Buy & Hold | −1.2% | +21.1% |
| DQN baseline (B1) | −2.2% | — |
| PPO baseline (B2) | +0.9% | — |
| **Final agent: PPO R3, 5-seed ensemble** | +3.1% (Sharpe 0.98) | **−17.5%** |

- **Chosen agent** (`DECISIONS.md` D16): PPO with multi-horizon features, positions [−1, 0, 1], reward ×100,
  normalisation and dropout 0.1, chosen on 6 validation months × 5 seeds, then retrained on train + validation.
  On validation: +3.1% on average vs −1.2% for the market, beats Buy & Hold in 67% of runs.
- **Why it failed on the test** (D5, D17): the agent learned on a falling year (−35%) and was validated on
  flat or falling months. During a month of strong rally, it stayed out of the market 60% of the time and short 35% of the time.
  This is the project's result: `eval/evaluation_results.csv` (produced once by `scripts/final_train.py`) was not modified,
  and no model was re-chosen on the test (D1).
- **Post-test analysis** (D17), on a new, never-seen test (17/09 → 01/12/2026, market −21.9%): the submitted model makes
  +14.7%; the same recipe retrained (chosen on validation before the new test) +38.0%; a "balanced" 2-year training
  −5.9%, and −7.7% long only. Same model, −17.5% in a rally and +14.7% in a decline:
  performance depends first on the market regime.
- The details of each phase (diagnosis, 3 optimisation steps, what worked and why) are in [`DECISIONS.md`](DECISIONS.md) (D10 to D17)
  and `notebooks/04b_experiments.ipynb`; the figures are in `results/figures/`.

## Installation

A dedicated environment is recommended (it avoids conflicts with Anaconda libraries compiled for NumPy 1.x):

```bash
conda create -n projet-rl python=3.12 -y
conda activate projet-rl
pip install -r requirements.txt
python -m ipykernel install --user --name projet-rl --display-name "Python (projet-rl)"
```

Then, in VS Code, choose the **Python (projet-rl)** kernel at the top right of the notebook.

On the first run, the data is downloaded from the public Binance API (no key needed) and cached in `data/` (not versioned).

## Structure

```
src/
  config.py       dates, paths, fees, positions (single source for the whole project)
  data.py         download, features (base / extended), normalisation, train/val/test split
  envs.py         make_env(), make_official_eval_env(), reward functions
  evaluation.py   evaluate_agent (exact copy of the notebook) + metrics + plots
  baselines.py    Random, Buy & Hold, Always Out
  utils.py        seeds, experiment log (log_experiment, summarize_experiments, fold_table, compare_experiments)
  experiment.py   run_experiment: trains an algorithm on N folds × seeds (in parallel with n_jobs)
  plan.py         phase 4 experiment plan (references R0-R3, experiments E1-E17)
  agents/
    common.py     MLP, observation copy, quick evaluation
    dqn.py        DQN (replay buffer, target network, ε-greedy; options Double DQN, PER, dropout)
    ppo.py        PPO (actor-critic, GAE, clipping, entropy; options dropout, oracle pre-training)
    bc.py         bonus E15: hindsight oracle (dynamic programming) + Behavior Cloning
scripts/
  run_phase4.py           runs experiments of the plan in parallel (python scripts/run_phase4.py E1 E3)
  build_notebooks.py      regenerates notebooks 04a / 04b
  final_train.py          phase 5: final training (5-seed ensemble) + eval/evaluation_results.csv
  post_test_scenarios.py  post-test analysis on new, unseen data (D17)
notebooks/
  01_data_env.ipynb       data, environment, naive baselines
  02_baseline_dqn.ipynb   DQN baseline (B1)
  03_baseline_ppo.ipynb   PPO baseline (B2)
  04a_diagnostic.ipynb    phase 3: diagnosis of the baselines and hypotheses
  04b_experiments.ipynb   phase 4: experiment results, step by step
results/
  experiments_log.csv     one row per run (exp_id, algo, fold, seed, metrics, config)
  figures/                figures from notebooks 04a / 04b and the post-test analysis (for the slides)
  runs/                   learning curves of each run (load_run_logs, not versioned)
models/                   trained agents (.pt, not versioned)
eval/
  evaluation_results.csv  file to submit (official test, run once)
  final_summary.json      metrics and configuration of the final run
  post_test/              post-test analysis: scenario results, choice made on validation
Project_Instruction.ipynb provided notebook (unchanged)
DECISIONS.md              decision log: finding -> decision -> why
```

## Quick start

```python
from src.data import load_dataset
from src.envs import make_env
from src.evaluation import evaluate
from src.baselines import buy_and_hold

ds = load_dataset(feature_set="base")          # options: "extended", normalize=True, train_years=3
env = make_env(ds.val)
metrics, history = evaluate(buy_and_hold(), env)

# Validation over 6 months (walk-forward), see DECISIONS.md D6 and D11
for fold in ds.walk_forward(n_folds=6):
    ...  # train on fold.train, evaluate on fold.val
```

Run an experiment (example: E1, reward ×100 on PPO):

```python
from src.experiment import run_experiment
from src.agents.ppo import PPOConfig
from src.envs import make_scaled_reward
from src.utils import fold_table

res = run_experiment("E1", "PPO", ds, PPOConfig(),
                     env_kwargs={"reward_function": make_scaled_reward(100)},
                     reward_label="log_return x100", notes="scaled reward")
fold_table("portfolio_return")   # compares E1 with the B2 baseline fold by fold
```

Run the phase 4 experiments (6 validation months × 3 seeds, 7 runs in parallel):

```bash
python scripts/run_phase4.py R0                # baselines B1 / B2 on the 6 folds
python scripts/run_phase4.py E1 E3 E5          # step 1 (see src/plan.py)
python scripts/run_phase4.py E10 --algos DQN --jobs 4
```

then compare in `notebooks/04b_experiments.ipynb` (`compare_experiments("R0", ["E1", "E3", "E5"])`).

> **Notebook `04a_diagnostic.ipynb` on a fresh clone**: it reads the baselines' learning curves from
> `results/runs/`, which are not versioned. Without them, it fails (`KeyError: 'algo'`). Run
> `python scripts/run_phase4.py R0` first (~10 min) to regenerate them. The other notebooks do not need them
> (`04b` only reads `results/experiments_log.csv`).

Final training and submission file (chosen configuration: PPO R3, see `DECISIONS.md` D16):

```bash
python scripts/final_train.py --dry-run   # check: train -> validation, does not touch the test (~2 min)
python scripts/final_train.py             # train + validation -> test, writes eval/evaluation_results.csv
```

The models are saved in `models/final/R3_PPO/seed*.pt` (reloadable with `EnsembleAgent.load`).

Post-test analysis (after the official result, see `DECISIONS.md` D17): three scenarios evaluated on a new,
never-seen test (17/09 → 01/12/2026):

```bash
python scripts/run_phase4.py SA SB SC --seeds 0 1 2 3 4   # validation (6 months ending 17/09/2026)
python scripts/post_test_scenarios.py                      # new test -> eval/post_test/
```

An agent must expose `choose_action_eval(state) -> int` (index in `POSITIONS`).

## Working rules

- One branch per task (`lea/...`, `leo/...`), merged into `main` once the code runs.
- Clear notebook outputs before committing.
- Choose models on **validation** (mean over the 6 walk-forward folds), never on the test.
- Every decision or change of method is recorded in `DECISIONS.md` (finding, decision, why).
- Every run is recorded with `src.utils.log_experiment` (3 seeds per configuration).

## Things to know

- `import gym_trading_env` turns **all warnings into errors** (`warnings.filterwarnings("error")` inside the library), which makes matplotlib and pandas crash. `src/envs.py` undoes this: import the env through `src.envs`, never `import gym_trading_env` directly in a notebook.
- The notebook's env starts from a **random initial position**: evaluation episodes can differ slightly. `make_env` starts at 0 by default (deterministic); `make_official_eval_env` reproduces the notebook's env.
- gym-trading-env returns its observation as a **view** on an internal array that it rewrites at each episode: always copy it before storing it (`src/agents/common.flat_obs`, D8).
- `load_dataset(synthetic=True)` generates fake data to test the code without internet. Never use it for results.
