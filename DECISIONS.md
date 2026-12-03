# Decision log

Every design choice or change is recorded here with **what we observed**, **what we decided** and **why**. This is the material for the "Optimisation" part (50% of the grade) and a ready answer to the jury's questions.

Rule: add a new entry for each decision, without rewriting old ones. If a decision is challenged, write a new entry that replaces it ("replaces D3").

| ID | Date | Topic | Decision | Status |
| --- | --- | --- | --- | --- |
| D1 | 29/11/2026 | Protocol | Validation = last month before the test; test used only once | Active, extended by D6 |
| D2 | 29/11/2026 | Data | 100% causal features, normalisation computed on the train set only | Active |
| D3 | 29/11/2026 | Environment | Initial position 0 for training and validation | Active |
| D4 | 29/11/2026 | Technical | Undo gym-trading-env's "warnings → errors" | Active |
| D5 | 29/11/2026 | Data | Configurable training length; 1 year for the baseline, 3 years tested (E16) | Active |
| D6 | 29/11/2026 | Protocol | Compare models on 3 validation months (walk-forward) | Active |
| D7 | 29/11/2026 | Analysis | The number of trades is a metric tracked in every run | Active |
| D8 | 29/11/2026 | Technical | Copy every observation before storing it (library bug) | Active |
| D9 | 29/11/2026 | Protocol | Common setup for the DQN and PPO baselines (same budget, same data) | Active |
| D10 | 29/11/2026 | Analysis | Baseline diagnosis: agents are blind to the market → priorities E1, E3, E2 | Active |
| D11 | 29/11/2026 | Protocol | Validation on 6 months (2 of them rising) instead of 3; extends D6 | Active |
| D12 | 29/11/2026 | Protocol | Step-by-step optimisation: one change at a time on an evolving reference | Active |
| D13 | 29/11/2026 | Analysis | Phase 3 (6 hypotheses) + step 1: R1 = reward ×100 + normalisation | Active |
| D14 | 30/11/2026 | Analysis | Step 2: R2 specific to each algorithm (PPO: features + no leverage; DQN: trading penalty) | Active |
| D15 | 30/11/2026 | Analysis | Step 3: algorithm-specific settings, 5-seed confirmation, R3 = R2 + dropout | Active |
| D16 | 30/11/2026 | Protocol | Final choice: PPO R3, 5-seed ensemble retrained on train + validation | Active |
| D17 | 01/12/2026 | Analysis | Official test result and post-test analysis on a new, unseen period | Active |

---

## D1 — Separate validation and test

- **Finding**: the instructions fix the test period (17/08 → 16/09/2026) and rank teams on it. Choosing a model or a hyperparameter by looking at the test would mean overfitting to that single month.
- **Decision**: the month before the test (17/07 → 16/08/2026) is used for validation. The train set runs from the start of the period to 16/07/2026. The test is run only once, to generate `evaluation_results.csv`. The final model is retrained on train + validation (`ds.train_full`).
- **Where**: `src/config.py` (`VAL_START`), `src/data.py` (`load_dataset`).

## D2 — Causal features and leak-free normalisation

- **Finding**: a feature that uses future information, or a normalisation computed over the whole period, gives over-optimistic results that do not hold on the test.
- **Decision**: all features only use the current candle and previous ones (rolling, ewm, positive shifts). The normalisation mean and standard deviation are computed on the train set, then applied unchanged to validation and test. The 7 "warm-up" days before the train set are only used to fill the rolling windows.
- **Where**: `src/data.py` (`add_base_features`, `add_extended_features`, `Normalizer`).

## D3 — Fixed initial position during training

- **Finding**: in gym-trading-env, the initial position is random by default (`initial_position="random"`). On validation, Buy & Hold evaluated 4 times in the notebook's env gives a gap to the market of −0.01%, 0.00%, −0.02% and −0.005%: only the fees of the first trade change with the random starting position. The effect is small, but it makes two identical runs not comparable to the hundredth.
- **Decision**: `make_env` starts at 0 (out of the market), so that two evaluations of the same agent give exactly the same result. `make_official_eval_env` keeps the behaviour of the provided notebook for the final submission.
- **Where**: `src/envs.py`.

## D4 — Neutralise the library's "warnings → errors"

- **Finding**: `import gym_trading_env` runs `warnings.filterwarnings("error")`. In notebook 01, simply drawing a matplotlib chart crashed (`RuntimeError` then `NotOneValueFound`), because an internal matplotlib warning had become an error.
- **Decision**: `src/envs.py` saves the warning filters before the import and restores them right after. The env is always imported through `src.envs`, never with `import gym_trading_env` directly.
- **Where**: `src/envs.py`, README.

## D5 — Train and test are in opposite market regimes

- **Finding** (real data, notebook 01):

  | Period | BTC return | Hourly volatility |
  | --- | --- | --- |
  | Train (17/08/2025 → 16/07/2026) | −45.6% | 0.47% |
  | Validation (17/07 → 16/08/2026) | −1.5% | 0.27% |
  | Test (17/08 → 16/09/2026) | +21.1% | 0.45% |

  An agent trained on a year of strong decline risks learning to stay out or to short, and missing the test's rally.
- **Decision**: the training length becomes a parameter (`load_dataset(train_years=...)`), which the instructions allow as long as the train set stays before the test. The **baseline keeps 1 year**, like the provided notebook, for a clean comparison. Experiment **E16** compares 1, 2 and 3 years of training, to see whether a history that also contains rising phases generalises better.
- **Addition (notebook 01, section 6, real data)**: over 3 years, the two previous years are strong rallies.

  | Period | BTC return | Hourly volatility |
  | --- | --- | --- |
  | 17/08/2023 → 16/08/2024 | +106.0% | 0.53% |
  | 17/08/2024 → 16/08/2025 | +98.3% | 0.50% |
  | 17/08/2025 → 16/08/2026 | −46.4% | 0.46% |
  | Test | +21.1% | 0.45% |

  With 3 years of training, the agent sees two rising years and one falling year, instead of a single falling year.
- **Hypothesis to check**: more history = more regimes seen = a policy less biased towards falls. Opposite risk: a policy too biased towards rises (2 years out of 3), or older data less representative of the current market. E16 will decide on the validation folds, which are all falling months: an agent that stays good on them with 3 years of training is not simply "always long".
- **Where**: `src/config.py` (`train_start_for`), `src/data.py` (`load_dataset`), notebook 01 section 6.

## D6 — Validate on several months

- **Finding**: a single validation month is too unstable to rank models. The last 3 months before the test are very different (real data):

  | Fold | Validation month | BTC return | Hourly volatility |
  | --- | --- | --- | --- |
  | fold1 | 17/07 → 16/08/2026 | −1.5% | 0.27% |
  | fold2 | 17/06 → 16/07/2026 | −2.9% | 0.47% |
  | fold3 | 17/05 → 16/06/2026 | −15.7% | 0.48% |

  Moreover, fold1 is an exceptionally calm month (volatility 0.27%/h), whereas fold2 and fold3 (0.47 and 0.48%/h) resemble the train and test periods (0.47 and 0.45%/h). Judging a model on fold1 alone means judging it on a market that does not look like the test.
- **Decision**: `ds.walk_forward(n_folds=3)` creates 3 splits. For each, we train only on what precedes the validation month (no fold sees its future), and the normalisation is recomputed on the fold's train set. To iterate quickly, we use fold1 alone. To **keep or reject an experiment**, we compare the mean over the 3 folds.
- **Cost**: 3 trainings per configuration (×3 seeds). The full walk-forward is therefore reserved for candidate configurations.
- **Where**: `src/data.py` (`Dataset.walk_forward`), notebook 01 section 7.

## D7 — Fees weigh heavily: track the number of trades

- **Finding** (validation, real data):

  | Baseline | Return | Trades over the month |
  | --- | --- | --- |
  | Always Out | 0.0% | 0 |
  | Buy & Hold | −1.6% | 1 |
  | Random | −10.2% ± 5.4% (10 seeds) | ~590 |

  The random agent loses about 10% in a month while the market only falls 1.5%. The gap comes mostly from fees and leverage: it changes position almost every hour.
- **Decision**: `compute_metrics` returns `n_trades`, `turnover` and the position breakdown, recorded in every run. If the DRL baselines trade a lot, experiment **E7** (position-change penalty) becomes a priority.
- **Where**: `src/evaluation.py`, `src/utils.py` (`log_experiment`).

## D8 — Copy observations (gym-trading-env bug)

- **Finding**: the observation returned by the env is a **view** on its internal array `_obs_array`, not a copy. The env rewrites this array (position and real position) at each new episode. Test: an observation was `[1, 1]` for the two dynamic features; after a `reset` and one step, the **same object** was `[-1, -0.99]`.
- **Consequence if ignored**: DQN's replay buffer silently gets corrupted. Old transitions change content after the fact, and the agent learns from states that never existed.
- **Decision**: `flat_obs` always makes a copy (`np.array(..., copy=True)`) before any storage. All agents go through this function.
- **Where**: `src/agents/common.py`.

## D9 — Common setup for the DQN and PPO baselines

- **Decision**: both baselines are the course's "vanilla" versions, trained in exactly the same setup:
  - base features of the provided notebook, **without normalisation**;
  - default reward (log return);
  - positions `[-1, 0, 0.5, 1, 2]`;
  - 1 year of data and episodes of one full year;
  - **160,000 steps** per run (about 20 passes over the train set);
  - 3 seeds × 3 walk-forward folds, i.e. 9 runs per algorithm.
- **Why**: a baseline must reflect the course without optimisation, otherwise we cannot measure what each change brings. The same step budget for both allows a fair comparison.
- **Hyperparameters**:
  - **DQN**: MLP 2×64, lr 1e-3, buffer 50k, batch 64, target every 1,000 updates, ε from 1 to 0.05 over 50% of the steps, γ 0.99.
  - **PPO**: shared tanh MLP 2×64, lr 3e-4, rollouts of 2,048 steps, 10 epochs, batch 64, clip 0.2, entropy 0.01, GAE λ 0.95, γ 0.99.
- **Where**: `src/agents/dqn.py`, `src/agents/ppo.py`, `src/experiment.py`, notebooks 02 and 03.

## D10 — Baseline diagnosis: the agents are blind to the market

- **Results** (validation, mean over 3 seeds, real data):

  | Agent | fold1 | fold2 | fold3 | Mean | Trades / month |
  | --- | --- | --- | --- | --- | --- |
  | Market (Buy & Hold) | −1.6% | −2.9% | −15.7% | −6.7% | 1 |
  | Always Out | 0.0% | 0.0% | 0.0% | 0.0% | 0 |
  | Random | −16.1% | −9.9% | −11.4% | −12.5% | 584 |
  | **DQN (B1)** | −0.8% | −0.6% | +1.3% | **0.0%** | 3 |
  | **PPO (B2)** | +0.5% | +1.7% | +7.9% | **+3.4%** | 0.7 |

  At first sight, both agents beat the market. **This is misleading.**
- **Finding 1 — a single position for the whole month**: in 17 of the 18 runs, the agent keeps the same position at least 99.4% of the time (the 18th: 94%). It has learned a fixed position: short, out of the market, half or fully long depending on the seed. Its result is therefore just the sign of this position multiplied by the direction of the market. Since the 3 validation months fall, a short or out-of-market position looks good.
- **Finding 2 — the decision does not depend on the market state**: on fold2, with the starting position fixed, DQN chooses the same action in 717 to 719 hours out of 719. Its Q-values vary about 5 times less between states than between actions (0.0002 vs 0.0005 to 0.0009). For PPO, the action probabilities vary about 10 times less between states than between actions (0.01–0.02 vs 0.17–0.27).
- **Finding 3 — huge variance across seeds**: on fold3, PPO makes −7.9% (seed 0) or +15.7% (seeds 1 and 2). During training, DQN's validation result jumps between +15% and −31% from one evaluation to the next, depending on the fixed position of the moment.
- **Finding 4 — the learning signal is tiny**:
  - DQN ends with a loss of 3e-5 and a mean Q of 0.09.
  - PPO's critic has a loss of 1e-5 to 1e-4.
  - PPO's entropy stays between 0.33 and 1.19 after 160,000 steps (1.61 = random policy): in training, the agent still changes position 1,100 to 4,900 times a year, and its last training episode ends between −57% and +12%, mostly because of fees.
- **Interpretation**:
  - Hourly rewards (~0.003) are too small to produce useful gradients.
  - The `open/high/low` features are all ≈ 1.00 ± 0.004, so almost constant for the network, for lack of normalisation.
  - With only 5 features over one hour, the state contains no usable information about the trend.
  - The only "signal" learned is the average trend of the train set (−46%), hence the short or out-of-market bias, **dangerous for the test (+21%)**.
- **Decision (phase 4 priorities)**:
  1. **E1**: scale the reward (×100).
  2. **E3**: normalise the features (z-score on the train set).
  3. **E2**: multi-horizon features (trend, volatility, momentum).
  4. Then **E5** (short episodes) and **E7** (trading penalty), and **E16** (3 years of training) to correct the bearish bias.

  New success criterion: an agent is only "better" if it beats the baseline on average over the 3 folds **and** its positions change with the market (not a fixed position).
- **For the presentation**: this is a great example of a "misleading result". The numbers beat the market, but the behaviour analysis shows there is no strategy.
- **Where**: notebooks 02 and 03 (sections 4 to 6), `results/experiments_log.csv` (B1, B2), `results/runs/`.

## D11 — Validate on 6 months, including rising months (extends D6)

- **Finding**: the 3 validation months of D6 **all fall** (−1.5%, −2.9%, −15.7%). The D10 diagnosis shows that the baselines learn a fixed position: over these 3 months, a short or out-of-market position mechanically "wins". Choosing models on these 3 months would therefore favour bearish policies, while the test rises (+21%). The 3 months before are different:

  | Fold | Validation month | BTC return | Hourly volatility |
  | --- | --- | --- | --- |
  | fold4 | 17/04 → 16/05/2026 | +4.3% | 0.34% |
  | fold5 | 17/03 → 16/04/2026 | −0.2% | 0.45% |
  | fold6 | 17/02 → 16/03/2026 | +8.7% | 0.58% |

- **Decision**: we validate on the **6 months** before the test (`n_folds=6`), i.e. 18 runs (6 months × 3 seeds) per configuration. The average market over these 6 months is −1.2% (instead of −6.7% over 3 months): an agent stuck on one position can no longer win simply thanks to the average direction. With 1 year of data, fold 6 has only 6 months of training, which is acceptable.
- **Cost**: `run_experiment(..., n_jobs=7)` runs in parallel (one core each, results identical to sequential mode, checked). A 160,000-step run takes ~1.3 min; a full configuration (18 runs) ~4 min.
- **Reproducibility**: B1 and B2 were re-run on the 6 folds with this protocol. On folds 1-3, the numbers differ slightly from D10 (different torch version, different number of threads): in RL, the same seed does not give the same result from one machine to another. We therefore only compare runs produced under the same conditions (shared log, same machine).
- **Where**: `src/experiment.py` (`n_jobs`), `scripts/run_phase4.py` (`N_FOLDS = 6`).

## D12 — Step-by-step optimisation plan

- **Finding**: some changes only make sense once the signal is usable. For example, a trading penalty (E7) is added to a reward that first needs scaling (E1), and extra features (E2) are useless if they are not normalised (E3). Testing each idea in isolation on the raw baseline would mostly measure noise.
- **Decision**: we proceed in steps. At each step, each experiment changes **one single thing** relative to the same reference. Changes that improve validation are kept and form the next reference:
  - **R0** = baselines B1 / B2. Step 1: E1 (reward ×100), E3 (normalisation), E5 (720 h episodes).
  - **R1** = R0 + changes kept in step 1. Step 2: state (E2, E4), actions (E6), reward (E7, E8), horizon (E9), training length (E16).
  - **R2** = R1 + changes kept in step 2. Step 3: algorithm-specific settings (E10-E14, E17) and oracle / BC bonus (E15).
  - **R3** = R2 + changes kept in step 3. It is then confirmed on more seeds before submission.
- **Criterion for keeping a change**: the mean paired gain (same month, same seed) is positive and stands out from seed noise (t ≥ 1, see `compare_experiments`). We also check that Sharpe and drawdown do not get worse, and that the agent does not stay stuck on one position (`stuck` share, D10 criterion). Failures are recorded with their explanation.
- **Where**: `src/plan.py` (references and experiments), `scripts/run_phase4.py`, `src/utils.py` (`compare_experiments`), `notebooks/04b_experiments.ipynb`.

## D13 — Phase 3: hypotheses, then optimisation step 1

- **Diagnosis over 6 months × 3 seeds** (`notebooks/04a_diagnostic.ipynb`, extends D10):
  - 100% of DQN runs and 89% of PPO runs stay ≥ 95% of the time on a single position. The actual return has a correlation of 0.98 (DQN) and 0.93 (PPO) with "dominant position × market return": no strategy.
  - Over a validation month, the argmax is the same action in 99.7% (DQN) to 100% (PPO) of hours. DQN's Q-values vary by 0.0002 from one hour to the next, vs 0.0012 from one action to another.
  - The fixed position depends on the seed and the month (short, out, 0.5, long or leveraged); in validation during training, the return varies by 16 points on average for DQN (up to 56) over the 2nd half of training.
  - Hourly reward: standard deviation 4.7e-3, median |r| 2e-3. `open/high/low` have a standard deviation of 0.004 around 1.
  - In training, the last episode (1 year) makes a median of 1,400 (DQN) to 2,800 (PPO) trades, for a median return of −42% and −13%: exploration pays the fees.
- **Hypotheses** (full table in notebook 04a, section 3):
  - **H1** signal too weak → E1; **H2** feature scales → E3; **H3** a single long episode → E5;
  - **H4** no trend information or memory → E2, E4;
  - **H5** leverage, short and fees → E6, E7, E8; **H6** a single falling year in training → E16, E6b.
- **Step 1 results** (18 runs per row, paired gain vs baseline):

  | Algo | Experiment | Mean return | Gain | t | Trades / month | Stuck |
  | --- | --- | --- | --- | --- | --- | --- |
  | DQN | B1 baseline | −2.2% | — | — | 6 | 100% |
  | DQN | E1 reward ×100 | −1.5% | +0.7 pt | 0.2 | 133 | **17%** |
  | DQN | E3 normalisation | −5.9% | −3.7 pts | −1.5 | 101 | 39% |
  | DQN | E5 720 h episodes | −0.7% | +1.5 pt | 0.9 | 4 | 100% |
  | PPO | B2 baseline | +0.9% | — | — | 13 | 89% |
  | PPO | E1 reward ×100 | −0.2% | −1.0 pt | −1.1 | 14 | 89% |
  | PPO | E3 normalisation | +3.1% | +2.2 pts | 0.9 | 213 | **11%** |
  | PPO | E5 720 h episodes | +0.6% | −0.3 pt | −0.1 | 4 | 83% |

- **Reading**: no single change passes the t ≥ 1 threshold on return. However, E1 (for DQN) and E3 (for PPO) fix the diagnosed defect: the agents are no longer stuck, and their decisions finally depend on the market. They then start trading a lot (100 to 200 times a month), and fees eat the gain: this is exactly what E7 (trading penalty) and E2/E4 (better state) target. E5 changes nothing as long as the agent is stuck.
- **Decision**: **R1 = R0 + E1 + E3**. Both are kept even though return does not improve yet: they are the condition for the agent to learn anything ("not stuck" criterion of D10/D12), and each one unlocks one of the two algorithms. E5 is rejected on R0 and re-tested on R1 (E5r). A deliberate exception to the t ≥ 1 criterion of D12, to be explained in the presentation.
- **Where**: `src/plan.py` (`REFERENCE_DELTAS["R1"]`), `results/experiments_log.csv` (B1, B2, E1, E3, E5).

## D14 — Step 2: state, actions, reward, horizon (vs R1)

- **Results** (18 runs per row, paired gain vs R1; changes kept in bold):

  | Experiment | DQN gain | t | DQN Sharpe | DQN trades | PPO gain | t | PPO Sharpe | PPO trades |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | R1 (reference) | +0.7% (level) | — | −0.33 | 413 | −0.3% (level) | — | −0.50 | 229 |
  | E2 multi-horizon features | −0.7 | −0.1 | −0.57 | 182 | **+6.1** | **1.9** | 1.77 | 104 |
  | E4a 12 h memory | −8.0 | −1.9 | −1.86 | 478 | −3.2 | −1.4 | −1.29 | 412 |
  | E4b 24 h memory | −13.4 | −2.9 | −2.92 | 482 | −4.5 | −1.8 | −1.60 | 456 |
  | E5r 720 h episodes | −3.7 | −0.7 | −1.46 | 414 | −1.9 | −0.9 | −0.94 | 232 |
  | E6a positions [−1, 0, 1] | −0.8 | −0.2 | −0.32 | 371 | **+3.1** | **1.2** | 0.71 | 154 |
  | E6b long only [0, 1] | −0.2 | −0.1 | −0.36 | 328 | +1.4 | 0.9 | 0.10 | 70 |
  | E7a trading penalty 0.05 | −4.6 | −0.9 | −1.41 | 369 | +2.0 | 0.8 | 1.45 | 49 |
  | E7b trading penalty 0.2 | **+3.6** | **0.9** | 0.71 | 187 | −3.5 | −1.6 | −0.03 | 2 |
  | E8a drawdown penalty | −4.5 | −1.0 | −0.86 | 448 | −0.6 | −0.2 | −0.13 | 20 |
  | E8b mean-variance | +1.2 | 0.3 | −0.09 | 462 | +0.9 | 0.4 | 0.31 | 107 |
  | E9a γ = 0.9 | −0.9 | −0.2 | −0.33 | 422 | +2.2 | 0.9 | 0.16 | 213 |
  | E9b γ = 0.95 | −3.6 | −1.1 | −0.93 | 435 | −1.0 | −0.4 | −0.76 | 218 |
  | E16 3 years of training | −5.4 | −1.3 | −1.61 | 345 | −3.3 | −1.6 | −0.70 | 277 |

- **What works**:
  - **PPO + multi-horizon features (E2)**: +6.1 points, Sharpe from −0.50 to 1.77, half as many trades. Confirms H4: with trend and volatility information, the policy has something to exploit.
  - **PPO without leverage (E6a)**: +3.1 points, wins 14 runs out of 18 (78%), lower drawdown. Confirms H5: the ×2 position mostly amplifies noise and fees.
  - **DQN + strong trading penalty (E7b)**: trades halved, Sharpe from −0.33 to 0.71, wins 67% of runs. t = 0.94, just below the threshold: kept, and flagged (same logic as D13: the change fixes a diagnosed defect, overtrading).
- **What does not work, and why**:
  - **Memory (E4a/E4b)**: the worst result of the step, for both algorithms. 53 and 101 inputs for ~8,000 training hours: the network learns the noise of past hours (overfitting), and trades even more. The useful information from the past is better summarised by a few indicators (E2) than by the raw history.
  - **3 years of training (E16)**: rejects H6. More history degrades both algorithms. The 2023-2025 regimes (strong rallies) do not resemble the validation months; non-stationarity outweighs the amount of data.
  - **720 h episodes (E5r)**: still no effect, or negative. The agent already sees each training hour ~20 times; changing the split brings no real diversity.
  - **Risk penalties (E8a/E8b)**: PPO freezes (94% of runs stuck with the drawdown penalty): staying out cancels the penalty. E8b strongly reduces PPO's drawdown (2.9% vs 12%) but with no return gain.
  - **The same change does not have the same effect on each algorithm**: the 0.2 penalty helps DQN but freezes PPO (2 trades per month, 100% stuck); at 0.05, it is the opposite. The E2 features help PPO but not DQN. PPO learns a smooth stochastic policy; DQN takes the argmax of noisy Q-values and needs a stronger brake on trading.
- **Decision**: references become specific to each algorithm.
  - **R2 (PPO)** = R1 + E2 + E6a. Their combination is checked by the R2 run itself.
  - **R2 (DQN)** = R1 + E7b.
- **Where**: `src/plan.py` (`REFERENCE_DELTAS["R2"]`, per-algorithm references), `scripts/run_phase4.py`, `src/data.py` (longer warm-up for lagged features).

## D15 — Step 3: algorithm-specific settings, 5-seed confirmation, R3

- **Finding (step 3, 18 runs, vs R2)**: paired gain in return points, t, Sharpe, trades / month.

  | Experiment | DQN gain | t | Sharpe | trades | PPO gain | t | Sharpe | trades |
  |---|---|---|---|---|---|---|---|---|
  | R2 (reference) | 4.3% | | 0.71 | 187 | 1.0% | | 0.18 | 92 |
  | E10 Double DQN | −3.0 | −0.7 | −0.25 | 169 | | | | |
  | E11 PER | −1.3 | −0.2 | 0.00 | 206 | | | | |
  | E10 + E11 | −9.4 | **−2.7** | −1.16 | 206 | | | | |
  | E12a entropy 0 | | | | | −2.0 | −1.2 | −0.37 | 93 |
  | E12b entropy 0.05 | | | | | +1.5 | 0.7 | 1.12 | 123 |
  | E13a GAE λ 0.9 | | | | | +2.4 | 1.0 | 0.91 | 114 |
  | E13b GAE λ 0.99 | | | | | −3.2 | −1.3 | −0.68 | 69 |
  | E14a network 2×128 | −2.6 | −0.7 | 0.08 | 233 | +2.5 | 0.8 | 1.08 | 120 |
  | E14b network 3×256 | −5.8 | −1.2 | −0.54 | 348 | +4.3 | 1.0 | 1.28 | 200 |
  | E14c dropout 0.1 | +1.7 | 0.4 | **0.95** | **91** | +2.6 | **1.2** | 1.13 | **53** |
  | E17a clip 0.1 | | | | | +0.7 | 0.3 | 0.33 | 106 |
  | E17b rollouts 4,096 | | | | | +0.1 | 0.1 | 0.31 | 109 |
  | E15b PPO pre-trained on the oracle | | | | | +2.0 | 0.8 | 0.71 | 96 |
  | E15a Behavior Cloning (oracle) | | | | | 0.4% absolute, Sharpe 0.12, 32 trades | | | |

- **Reading**:
  - **The "classic" DQN improvements do not help here.** Double DQN and PER fix problems (overestimation, rare transitions) that are not the limiting factor: the signal is very noisy, and PER precisely over-samples large TD errors, i.e. the noise. Both together are clearly worse (t = −2.7).
  - **More capacity = more trading.** Large networks trade twice as much (DQN 348 trades/month); the apparent gain of PPO 3×256 comes with a standard deviation that doubles.
  - **Dropout is the only change that helps both algorithms**: it regularises (the train set is a single year, different from the validation months), halves the trades and improves the Sharpe. Consistent with D14: the main problem is overfitting the train set, not underfitting.
  - **Offline RL bonus (E15)**: imitating the hindsight oracle gives a very restrained agent (32 trades/month) but no gain; pre-training PPO on the oracle gives +2 points, within the noise. The oracle is too "perfect": its decisions depend on the future, which the features only weakly predict.
- **Confirmation on 5 seeds × 6 months = 30 runs** (IDs C*, so as not to mix them with the 3-seed runs):

  | Candidate | mean | std | t vs control | Sharpe | drawdown | trades |
  |---|---|---|---|---|---|---|
  | C0p R2 PPO (control) | 3.0% | 8.8 | | 0.82 | 9.7% | 92 |
  | **C1p R2 + dropout** | **3.1%** | 8.7 | 0.0 | **0.98** | 9.5% | **52** |
  | C2p R2 + dropout + 3×256 | 3.0% | 10.5 | 0.0 | 0.69 | 9.4% | 65 |
  | C3p E2 only (leverage kept) + dropout | 0.5% | 10.6 | −1.1 | 0.48 | 10.8% | 77 |
  | C4p E2 only (control) | 3.5% | 14.3 | 0.2 | 1.05 | 12.2% | 103 |
  | C0d R2 DQN (control) | 2.6% | 16.7 | | 0.33 | 17.1% | 184 |
  | **C1d R2 DQN + dropout** | **6.0%** | 13.9 | 0.95 | **0.93** | 14.2% | **89** |

  - With 3 seeds, R2 PPO looked much worse than E2 alone (1.0% vs 5.9%). With 5 seeds, the gap disappears (3.0% vs 3.5%, t = 0.2) and R2 has 40% less volatility: **it was seed noise**. Lesson: 3 seeds are enough to eliminate bad ideas, not to separate close configurations.
  - The return gain of PPO 3×256 (E14b) is not confirmed.
- **Decision**: **R3 = R2 + dropout 0.1** for both algorithms (`REFERENCE_DELTAS["R3"]`, runs C1d / C1p). For PPO the t ≥ 1 criterion is not met on return, but dropout is kept because it improves the Sharpe and cuts trades by 44% at equal return (less exposed to fees on an unknown month).
- **Where**: `src/plan.py` (E10-E17, C0p-C1d, R3), `src/agents/dqn.py` (PER, dropout), `src/agents/ppo.py` (dropout, pre-training), `src/agents/bc.py` (oracle, BC), `notebooks/04b_experiments.ipynb`.

## D16 — Final choice: PPO R3, 5-seed ensemble retrained on train + validation

- **Finding (30 paired runs, R3)**:

  | | mean | median | worst run | beats Buy & Hold | losing runs | Sharpe | drawdown |
  |---|---|---|---|---|---|---|---|
  | DQN R3 | 6.0% | 1.8% | −19.5% | 50% | 43% | 0.93 | 14.2% |
  | **PPO R3** | 3.1% | 2.0% | −19.3% | **67%** | **27%** | 0.98 | **9.5%** |

  DQN − PPO gap: +2.9 points, t = 0.87, DQN wins 50% of pairs: not significant. DQN's extra return comes mostly from the crash month (fold 3: +20.7% on average thanks to shorting); without that month, PPO does better (5.3% vs 3.1%).
- **Decision**: **PPO R3** for the final evaluation: same median return, but more consistent (beats the market 2 months out of 3, half as many losing runs), lower drawdown, half as many trades, and no leverage (positions [−1, 0, 1]). On a single unknown test month, we favour consistency over the mean.
- **Final training** (`scripts/final_train.py`):
  - retrained on **train + validation** (17/08/2025 → 16/08/2026), normalisation recomputed on this data only; the test is never seen before the evaluation;
  - **5 seeds combined into an ensemble** (mean of the action probabilities): the standard deviation across seeds is of the same order as the mean return (D15), so choosing "the best seed" would be choosing luck; the ensemble reduces this variance without looking at the test;
  - same budget as the experiments (160,000 steps per seed);
  - a single run of `evaluate_agent` (exact copy of the provided notebook) on the test env configured as in the notebook → `eval/evaluation_results.csv`.
- **Check**: `python scripts/final_train.py --dry-run` runs the whole pipeline again, training on the train set only and evaluating on validation (`eval/dry_run_results.csv`).
- **Where**: `scripts/final_train.py`, `src/plan.py` (R3).

## D17 — Official test result and post-test analysis on a new, unseen period

- **Official result (unchanged, this is the project's result)**: PPO R3, 5-seed ensemble, test 17/08 → 16/09/2026:
  **−17.5%** vs **+21.1%** for Buy & Hold (`eval/evaluation_results.csv`). The agent stayed out of the market 60% of the time
  and short 35% of the time during a strong rally. This is the risk identified as early as D5: a one-year training period in decline
  (−35%), and flat or falling validation months, which could not reward an agent able to follow a rally.
  In line with D1, this file is not modified and no model is re-chosen on this month.
- **Why a post-test analysis**: to understand whether the failure comes from the method or from the market regime, without
  choosing on the official test. We use data nobody had looked at: **17/09 → 01/12/2026**
  ("new test", −21.9% for the market: +6.9%, then −20.5%, then −7.8% over half a month).
- **Protocol** (`scripts/post_test_scenarios.py`, scenarios SA/SB/SC in `src/plan.py`):
  - everything is shifted by one month: the 6 validation months end on 17/09/2026, and the official test month (rising) becomes fold 1;
  - three scenarios fixed in advance: **A** = same recipe (1 year of training); **B** = 2 years of training, chosen because they contain
    rises, flat periods and falls (+32%, 10 rising months, 8 flat, 6 falling; 1 year = −35%, 3 years = +188%);
    **C** = B long only; plus **A0** = the submitted model replayed as is;
  - choice made on validation, **written and committed before running the new test** (`eval/post_test/validation_choice.md`, commit 3ef3b0e);
  - all four scenarios are evaluated once and all reported.
- **Validation (30 runs)**: A +0.1%; B −1.9% (t = −1.1); C −1.5% (t = −0.9) → **A chosen**. C fixes the rising month
  (+0.5% vs −16% for A) but loses on the crash month (−12.6%).
- **New test (5-seed ensemble, initial position 0)**:

  | Scenario | new test | 17/09-17/10 (+6.9%) | 17/10-17/11 (−20.5%) | 17/11-01/12 (−7.8%) | Sharpe | drawdown | trades |
  |---|---|---|---|---|---|---|---|
  | Buy & Hold | −21.9% | | | | | | |
  | A0 submitted model | +14.7% | −6.0% | +8.1% | +12.8% | 1.96 | 13.7% | 153 |
  | **A (chosen)** | **+38.0%** | +1.8% | +13.5% | +19.4% | 4.92 | 5.5% | 141 |
  | B 2 years | −5.9% | +4.8% | −10.6% | +0.8% | −0.82 | 25.5% | 176 |
  | C 2 years long only | −7.7% | +2.1% | −10.6% | +1.5% | −1.15 | 22.5% | 129 |

  `evaluate_agent` (10 episodes, random initial position) gives the same numbers within 0.1 point (`eval/post_test/*_results.csv`).
- **Reading**:
  - **Selection on validation holds out of sample**: the predicted order (A ahead of B and C) is found again on the new test.
  - **A "balanced" training period does not solve the problem**: B and C lose less than the market but lose money; as with E16,
    adding older history (2024-2025, bullish) degrades the agent on recent months. Non-stationarity wins.
  - **The agent is a bear-market agent**: it wins when BTC falls (short / out of the market) and misses rallies
    (the +6.9% month: −6.0% for A0, +1.8% for A). The official test (+21%) was the worst case for it; the new test,
    mostly falling, the favourable case. The same model (A0) makes −17.5% on one and +14.7% on the other: **performance
    depends first on the market regime**, not only on the method.
  - **Reproducibility**: retrained on another machine, the submitted model makes −9.5% on the official month (vs −17.5% on
    Léa's machine): same diagnosis, but training is not bit-for-bit identical from one machine to another; the gap stays within the
    seed dispersion measured in D15 (standard deviation ≈ 9 points).
- **Limits**: a single new test of 2.5 months, mostly falling; these numbers do not replace the official result and do not
  prove that the agent would beat a rising market. A natural next step: an agent that detects the regime (long-term trend as
  input, or one model per regime) rather than a single agent trained on one regime.
- **Where**: `src/data.py` (`load_dataset(test_start, test_end)`), `src/plan.py` (SA/SB/SC), `scripts/post_test_scenarios.py`,
  `eval/post_test/`, `results/figures/post_test_scenarios.png`.

---

## Template for a new entry

```markdown
## Dx — Short title

- **Finding**: what we observed, with the numbers and the run concerned (exp_id, seed).
- **Decision**: what we change.
- **Why**: the link between the finding and the decision (reference to the course if possible).
- **Result**: to fill in after the experiment (kept / rejected, with numbers).
- **Where**: files changed.
```
