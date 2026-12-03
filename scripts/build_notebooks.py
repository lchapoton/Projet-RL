"""Generates notebooks 04a (diagnosis) and 04b (experiments) from Python cells.

The notebooks run no training: they read results/experiments_log.csv, results/runs/
and models/ (produced by scripts/run_phase4.py) and save the figures in
results/figures/ for the slides.
"""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SETUP = '''import sys, json
from pathlib import Path
ROOT = Path.cwd() if (Path.cwd() / "src").is_dir() else Path.cwd().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from src import config as C, plan
from src.data import load_dataset
from src.envs import make_env
from src.evaluation import run_episode, compute_metrics
from src.experiment import load_run_logs
from src.agents.dqn import DQNAgent
from src.agents.ppo import PPOAgent
from src.utils import read_log, compare_experiments

FIG = C.RESULTS_DIR / "figures"
FIG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
log = read_log()
log = log[log.split == "val"]
# An experiment re-run with a different config: keep only the most recent one.
_latest = log.sort_values("timestamp").groupby(["exp_id", "algo"])["config"].last()
log = log[[c == _latest[(e, a)] for e, a, c in zip(log.exp_id, log.algo, log.config)]]
FOLDS = [f"fold{k}" for k in range(1, 7)]
'''


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def diagnostic():
    cells = [
        md("""
# 04a — Diagnosis of the baselines (Phase 3)

This notebook analyses the phase 2 baselines **B1 (DQN)** and **B2 (PPO)** to derive
**testable hypotheses** ("we observe X, we think it is caused by Y, so we test Z").
It complements entry D10 of `DECISIONS.md` and is the starting point of the phase 4 plan.

No training here: we read the log (`results/experiments_log.csv`), the curves
(`results/runs/`) and the models (`models/`) produced by `scripts/run_phase4.py R0`.

**Protocol** (D11): 6 walk-forward validation months × 3 seeds = 18 runs per algorithm.
The first 3 months (folds 1-3) all fall; folds 4 and 6 rise (+4.3%, +8.7%).
"""),
        code(SETUP),
        md("## 1. The validation markets and the naive references"),
        code('''
market = log[log.algo == "Buy & Hold"].groupby("fold")["portfolio_return"].mean().reindex(FOLDS)
naive = log[log.exp_id == "B0"].pivot_table(index="algo", columns="fold", values="portfolio_return").reindex(columns=FOLDS)
naive["mean"] = naive.mean(axis=1)
naive
'''),
        md("## 2. Baseline results over the 6 months"),
        code('''
base = log[log.exp_id.isin(["B1", "B2"])].copy()
table = base.pivot_table(index="algo", columns="fold", values="portfolio_return", aggfunc="mean").reindex(columns=FOLDS)
table["mean"] = table.mean(axis=1)
table.loc["Buy & Hold"] = list(market) + [market.mean()]
table
'''),
        code('''
compare_experiments("R0", [], ref_runs=plan.REFERENCE_RUNS["R0"])[["n_runs", "mean", "std", "sharpe", "max_drawdown", "n_trades", "stuck"]]
'''),
        md("""
### Finding 1 — the result is just "fixed position × market direction"

If the agent keeps the same position all month, its return is roughly
`position × market return`. The plot compares each run's actual return with this
prediction: if the points fall on the diagonal, there is no strategy.
"""),
        code('''
def dominant_position(s):
    d = json.loads(s)
    return float(max(d, key=d.get))

base["dominant"] = base["position_distribution"].map(dominant_position)
base["share"] = base["position_distribution"].map(lambda s: max(json.loads(s).values()))
base["predicted"] = base["dominant"] * base["market_return"]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, algo in zip(axes, ["DQN", "PPO"]):
    d = base[base.algo == algo]
    sc = ax.scatter(d["predicted"], d["portfolio_return"], c=d["dominant"], cmap="coolwarm", vmin=-1, vmax=2, s=40)
    lim = [min(d.predicted.min(), d.portfolio_return.min()) - 0.02, max(d.predicted.max(), d.portfolio_return.max()) + 0.02]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xlabel("dominant position × market return")
    ax.set_ylabel("agent's actual return")
    ax.set_title(f"{algo}: 18 runs (6 months × 3 seeds)")
fig.colorbar(sc, ax=axes, label="dominant position")
plt.savefig(FIG / "diag_fixed_position.png", bbox_inches="tight")
plt.show()
print("Share of stuck runs (>= 95% of the time in one position):")
print(base.groupby("algo")["share"].apply(lambda s: (s >= 0.95).mean()))
print("Correlation actual return / fixed-position prediction:")
print({a: round(np.corrcoef(d.predicted, d.portfolio_return)[0, 1], 3) for a, d in base.groupby("algo")})
'''),
        code('''
# Which fixed position did each run learn? (one row per algo × seed, one column per month)
base.pivot_table(index=["algo", "seed"], columns="fold", values="dominant").reindex(columns=FOLDS)
'''),
        md("""
### Finding 2 — learning curves: no convergence, unstable validation

Left: return of the training episodes (1 year each). Right: return on the validation
month, measured every 10,000 steps. A validation that jumps from one extreme to the
other signals an agent switching from one fixed position to another.
"""),
        code('''
fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharex="col")
for row, (exp, algo) in enumerate([("B1", "DQN"), ("B2", "PPO")]):
    runs = load_run_logs(exp, algo)
    for (fold, seed), lg in runs.items():
        if fold not in ("fold1", "fold4"):
            continue
        style = "-" if fold == "fold1" else "--"
        e, v = lg.get("episodes"), lg.get("evals")
        if e is not None and len(e):
            axes[row, 0].plot(e["step"], e["portfolio_return"], style, lw=1, alpha=0.8, label=f"{fold} s{seed}")
        if v is not None and len(v):
            axes[row, 1].plot(v["step"], v["val_return"], style, marker=".", lw=1, alpha=0.8, label=f"{fold} s{seed}")
    axes[row, 0].set_title(f"{algo} — return of the training episodes")
    axes[row, 1].set_title(f"{algo} — validation return during training")
    axes[row, 0].set_ylabel("return")
axes[0, 1].legend(fontsize=7, ncol=2)
axes[1, 0].set_xlabel("steps"); axes[1, 1].set_xlabel("steps")
plt.tight_layout(); plt.savefig(FIG / "diag_learning_curves.png", bbox_inches="tight"); plt.show()
'''),
        code('''
# Instability: range of validation returns during the 2nd half of training
rows = []
for exp, algo in [("B1", "DQN"), ("B2", "PPO")]:
    for (fold, seed), lg in load_run_logs(exp, algo).items():
        v = lg["evals"]
        late = v[v.step > v.step.max() / 2]["val_return"]
        rows.append({"algo": algo, "fold": fold, "seed": seed, "min": late.min(), "max": late.max(),
                     "amplitude": late.max() - late.min()})
inst = pd.DataFrame(rows)
inst.groupby("algo")[["amplitude"]].describe()
'''),
        md("""
### Finding 3 — a tiny learning signal

DQN: loss and mean Q. PPO: entropy (ln 5 ≈ 1.61 = uniform policy), critic loss, KL.
"""),
        code('''
fig, axes = plt.subplots(1, 4, figsize=(17, 3.4))
for (fold, seed), lg in load_run_logs("B1", "DQN").items():
    u = lg["updates"]
    axes[0].plot(u["step"], u["loss"], lw=0.6, alpha=0.6)
    axes[1].plot(u["step"], u["q_mean"], lw=0.6, alpha=0.6)
for (fold, seed), lg in load_run_logs("B2", "PPO").items():
    u = lg["updates"]
    axes[2].plot(u["step"], u["entropy"], lw=0.6, alpha=0.6)
    axes[3].plot(u["step"], u["value_loss"], lw=0.6, alpha=0.6)
axes[0].set_yscale("log"); axes[3].set_yscale("log")
axes[2].axhline(np.log(5), color="k", ls="--", lw=0.8)
for ax, t in zip(axes, ["DQN loss (log)", "DQN mean Q", "PPO entropy", "PPO critic loss (log)"]):
    ax.set_title(t); ax.set_xlabel("steps")
plt.tight_layout(); plt.savefig(FIG / "diag_losses.png", bbox_inches="tight"); plt.show()
'''),
        code('''
ds = load_dataset("base", verbose=False)
r = np.log(ds.train["close"]).diff().dropna()
print(f"Hourly reward (log return, position 1): mean {r.mean():.2e}, std {r.std():.2e}, "
      f"median |r| {r.abs().median():.2e}")
print("Scale of the base features on train (before normalisation):")
ds.train[ds.features].describe().T[["mean", "std", "min", "max"]]
'''),
        md("""
### Finding 4 — the decision does not depend on the market state

For a trained model, we compute the Q-values (DQN) or action probabilities (PPO) over
every hour of the validation month, with a fixed starting position. We compare:
- the variation **between states** (std of the same action from one hour to the next),
- the gap **between actions** (mean gap between the best action and the others).

If the first is much smaller than the second, the argmax is the same everywhere: the agent
ignores the market.
"""),
        code('''
def state_dependence(exp, algo, fold, seed, ds):
    path = C.MODELS_DIR / f"{exp}_{algo}_{fold}_seed{seed}.pt"
    agent = (DQNAgent if algo == "DQN" else PPOAgent).load(path)
    k = int(fold.replace("fold", ""))
    val = ds.walk_forward(n_folds=6)[k - 1].val
    env = make_env(val)
    obs, _ = env.reset(seed=0)
    feats = []
    done = trunc = False
    while not (done or trunc):
        feats.append(np.array(obs, dtype=np.float32).copy())
        obs, _, done, trunc, _ = env.step(1)  # fixed position (out of the market) to isolate the effect of the market
    X = torch.as_tensor(np.array(feats))
    with torch.no_grad():
        if algo == "DQN":
            out = agent.q(X).numpy()
        else:
            out = torch.softmax(agent.net(X)[0], -1).numpy()
    between_states = out.std(axis=0).mean()
    srt = np.sort(out, axis=1)
    between_actions = (srt[:, -1:] - srt[:, :-1]).mean()
    argmax_share = np.bincount(out.argmax(1), minlength=out.shape[1]).max() / len(out)
    return {"algo": algo, "fold": fold, "seed": seed, "variation between states": between_states,
            "gap between actions": between_actions, "ratio": between_actions / between_states,
            "share of the most chosen action": argmax_share}

rows = [state_dependence(e, a, f, s, ds) for e, a in [("B1", "DQN"), ("B2", "PPO")]
        for f in FOLDS for s in (0, 1, 2) if (C.MODELS_DIR / f"{e}_{a}_{f}_seed{s}.pt").exists()]
sd = pd.DataFrame(rows)
sd.groupby("algo")[["variation between states", "gap between actions", "ratio", "share of the most chosen action"]].median()
'''),
        md("""
### Finding 5 — while training, the agent trades a lot and pays the fees

Number of position changes per training episode (1 year) and return of these episodes.
The contrast with validation (≈ 1 trade) comes from exploration (ε-greedy for DQN,
stochastic policy for PPO).
"""),
        code('''
rows = []
for exp, algo in [("B1", "DQN"), ("B2", "PPO")]:
    for (fold, seed), lg in load_run_logs(exp, algo).items():
        e = lg["episodes"]
        last = e.iloc[-1]
        rows.append({"algo": algo, "fold": fold, "seed": seed, "trades last episode": last["n_trades"],
                     "return last episode": last["portfolio_return"],
                     "bankruptcies": int(e["bankrupt"].sum())})
pd.DataFrame(rows).drop(columns=["fold", "seed"]).groupby("algo").agg(["median", "min", "max"])
'''),
        md("""
### Finding 6 — market regime: the training set is a bear year

The training year falls by 46%; the learned fixed position mostly reflects this average
trend (short or out of the market). The test (17/08 → 16/09/2026) rises by 21% (D5).
"""),
        code('''
dom = base.groupby(["algo", "dominant"]).size().unstack(fill_value=0)
dom
'''),
        md("""
## 3. Hypotheses → experiments

| # | We observe… | We think it is caused by… | So we test… |
|---|---|---|---|
| H1 | DQN loss ~1e-5, mean Q ~0.1, PPO critic loss ~1e-5; Q-values barely change from one state to another | hourly rewards around 1e-3: gradients are tiny compared with initialisation noise | **E1** reward ×100 |
| H2 | `open/high/low` ≈ 1.00 ± 0.004; volume between 0 and 1; positions between −1 and 2 | features on very different scales, almost constant for the network | **E3** z-score (train statistics) |
| H3 | a single one-year trajectory, always from the same point; ~20 episodes in total | little diversity of starts, the agent always sees the same sequence | **E5** 720-hour episodes with a random start |
| H4 | same decision whatever the hour (finding 4) | the state (5 features of a single hour) holds no trend information and no memory | **E2** multi-horizon features, **E4** memory (lagged features) |
| H5 | extreme positions (−1, 2) learned, large drawdowns; 1,000 to 5,000 trades/year in training | leverage and shorts amplify noise and fees; exploration pays fees every hour | **E6** smaller action space, **E7** trading penalty, **E8** risk-adjusted reward |
| H6 | the learned fixed position follows the training trend (−46%) | a single bear year in training: short bias, dangerous for a rising test (+21%) | **E16** 3 years of training, **E6b** long only |

Order: E1, E3, E5 first (step 1, quick and probably decisive), then the state / action /
reward experiments on reference R1 (step 2), then the algorithm-specific settings on R2
(step 3). See `DECISIONS.md` D11-D12 and `04b_experiments.ipynb`.
"""),
    ]
    return cells


def experiments():
    cells = [
        md("""
# 04b — Optimisation experiments (Phase 4)

Each experiment changes **one single thing** compared with a reference configuration
(see `src/plan.py` and `DECISIONS.md` D12). All are evaluated on **6 validation months
× 3 seeds = 18 runs** per algorithm, with the same metrics.

How to read the tables (`compare_experiments`):
- `mean ± std`: mean return over the 18 runs and spread;
- `delta`: mean **paired** gain (same month, same seed) vs the reference;
- `t`: delta / standard error. |t| < 1 → within seed noise, not a real difference;
- `win_rate`: share of the 18 runs where the experiment beats the reference;
- `stuck`: share of runs stuck on one position (>= 95% of the time);
- `sharpe`, `max_drawdown`, `n_trades`: means.

Training is run by `scripts/run_phase4.py`; this notebook reads the results.
"""),
        code(SETUP),
        code('''
COLS = ["n_runs", "mean", "std", "delta", "t", "win_rate", "sharpe", "max_drawdown", "n_trades", "stuck"]

def show(ref, exps, algos=("DQN", "PPO"), **kw):
    ref_runs = plan.REFERENCE_RUNS.get(ref)
    out = compare_experiments(ref, exps, algos=algos, ref_runs=ref_runs, **kw)[COLS]
    labels = {e: plan.EXPERIMENTS[e]["label"] for e in exps if e in plan.EXPERIMENTS}
    out.insert(0, "change", [labels.get(i[1], "reference") for i in out.index])
    return out

def bar(ref, exps, title, fname, algos=("DQN", "PPO")):
    t = compare_experiments(ref, exps, algos=algos, ref_runs=plan.REFERENCE_RUNS.get(ref)).reset_index()
    fig, axes = plt.subplots(1, len(algos), figsize=(6 * len(algos), 3.6), squeeze=False)
    for ax, algo in zip(axes[0], algos):
        d = t[t.algo == algo]
        colors = ["#888888"] + ["#2a7ab9" if x > 0 else "#c0392b" for x in d["delta"].iloc[1:]]
        ax.bar(d["exp_id"], d["mean"] * 100, yerr=d["std"] * 100 / np.sqrt(d["n_runs"]), color=colors, capsize=3)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"{algo}"); ax.set_ylabel("mean validation return (%)")
    fig.suptitle(title); plt.tight_layout(); plt.savefig(FIG / fname, bbox_inches="tight"); plt.show()
'''),
        md("## Step 1 — signal, scale and episodes (reference R0 = baselines B1 / B2)"),
        code('show("R0", ["E1", "E3", "E5"])'),
        code('bar("R0", ["E1", "E3", "E5"], "Step 1 vs baseline", "stage1.png")'),
        md("""
**Reading (D13)**: no single change reaches t >= 1 on return, but E1 (DQN) and E3 (PPO)
unstick the agents (`stuck` column). They then trade a lot and the fees eat the gain.
→ **R1 = R0 + E1 + E3**.
"""),
        md("## Step 2 — state, actions, reward, horizon (reference R1 = reward ×100 + normalisation)"),
        code('STAGE2 = ["E2", "E4a", "E4b", "E5r", "E6a", "E6b", "E7a", "E7b", "E8a", "E8b", "E9a", "E9b", "E16"]\nshow("R1", STAGE2)'),
        code('bar("R1", STAGE2, "Step 2 vs R1", "stage2.png")'),
        md("## Step 3 — algorithm-specific settings (reference R2)"),
        code('STAGE3_DQN = ["E10", "E11", "E10E11", "E14a", "E14b", "E14c"]\nshow("R2", STAGE3_DQN, algos=("DQN",))'),
        code('STAGE3_PPO = ["E12a", "E12b", "E13a", "E13b", "E14a", "E14b", "E14c", "E17a", "E17b", "E15b"]\nshow("R2", STAGE3_PPO, algos=("PPO",))'),
        md("""
**Reading (D15)**: Double DQN and PER do not help (together: t = −2.7); large networks trade
twice as much; **dropout** is the only change that helps both algorithms (trades ÷ 2, Sharpe ↑).
"""),
        code('bar("R2", STAGE3_DQN, "Step 3 DQN vs R2", "stage3_dqn.png", algos=("DQN",))'),
        code('bar("R2", STAGE3_PPO, "Step 3 PPO vs R2", "stage3_ppo.png", algos=("PPO",))'),
        md("""
## Confirmation of the candidates on 5 seeds × 6 months = 30 runs

Candidates are re-run with new ids (C*). C0p / C0d = R2 re-run (controls).
"""),
        code('show("C0p", ["C1p", "C2p", "C3p", "C4p"], algos=("PPO",))'),
        code('show("C0d", ["C1d"], algos=("DQN",))'),
        md("""
**Reading (D15)**: with 5 seeds, the gap between R2 PPO and E2 alone seen with 3 seeds disappears (seed noise).
→ **R3 = R2 + dropout 0.1** for both algorithms (runs C1d / C1p).
"""),
        md("## Robustness: R3 month by month against Buy & Hold"),
        code('''
r3 = {a: log[(log.exp_id == e) & (log.algo == a)] for a, e in plan.REFERENCE_RUNS["R3"].items()}
month = pd.DataFrame({f"{a} R3": d.groupby("fold").portfolio_return.mean() for a, d in r3.items()})
month["Buy & Hold"] = r3["PPO"].groupby("fold").market_return.mean()
for a, d in r3.items():
    month[f"{a} beats B&H (share of seeds)"] = d.assign(w=d.portfolio_return > d.market_return).groupby("fold").w.mean()
ax = month[["DQN R3", "PPO R3", "Buy & Hold"]].mul(100).plot.bar(figsize=(9, 3.6), color=["#c98a2b", "#2a7ab9", "#888888"])
ax.axhline(0, color="k", lw=0.6); ax.set_ylabel("monthly return (%)"); ax.set_title("R3 vs Buy & Hold, validation months")
plt.tight_layout(); plt.savefig(FIG / "robustness_months.png", bbox_inches="tight"); plt.show()
month.round(3)
'''),
        code('''
d, p_ = (r3[a].set_index(["fold", "seed"]).portfolio_return.sort_index() for a in ("DQN", "PPO"))
diff = d - p_
print(f"DQN − PPO: {diff.mean():+.2%}, t = {diff.mean() / diff.std() * np.sqrt(len(diff)):.2f}, DQN wins {(diff > 0).mean():.0%} of pairs")
for a, s_ in (("DQN", d), ("PPO", p_)):
    m = r3[a].set_index(["fold", "seed"]).market_return.sort_index()
    print(f"{a}: median {s_.median():+.2%}, worst {s_.min():+.2%}, beats B&H {(s_ > m).mean():.0%}, losing runs {(s_ < 0).mean():.0%}")
'''),
        md("""
**Final choice (D16)**: **PPO R3**. DQN's mean advantage is not significant and comes from the crash month;
PPO is more regular (beats the market 2 months out of 3), with a lower drawdown and no leverage.
It is retrained on train + validation as a 5-seed ensemble by `scripts/final_train.py`.
"""),
        md("## Summary: baseline → R1 → R2 → R3 over the 6 months"),
        code('''
from src.utils import read_log
# R3 = runs C1d / C1p (5 seeds); the other steps have 3 seeds
chain = {"DQN": ["B1", "R1", "R2", "C1d"], "PPO": ["B2", "R1", "R2", "C1p"]}
rows = []
for algo, ids in chain.items():
    for e in ids:
        d = log[(log.exp_id == e) & (log.algo == algo)]
        if len(d):
            rows.append({"algo": algo, "step": {"C1d": "R3", "C1p": "R3"}.get(e, e), "mean return": d.portfolio_return.mean(),
                         "std": d.portfolio_return.std(), "sharpe": d.sharpe.mean(),
                         "max drawdown": d.max_drawdown.mean(), "trades / month": d.n_trades.mean()})
mk = log[log.algo == "Buy & Hold"].portfolio_return.mean()
print(f"Mean Buy & Hold over the 6 months: {mk:+.2%}")
pd.DataFrame(rows).set_index(["algo", "step"])
'''),
    ]
    return cells


for name, builder in [("04a_diagnostic.ipynb", diagnostic), ("04b_experiments.ipynb", experiments)]:
    nb = nbf.v4.new_notebook()
    nb.cells = builder()
    nb.metadata["kernelspec"] = {"name": "projet-rl", "display_name": "Python (projet-rl)", "language": "python"}
    nbf.write(nb, ROOT / "notebooks" / name)
    print("written", name)
