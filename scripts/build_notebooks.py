"""Génère les notebooks 04a (diagnostic) et 04b (expériences) à partir de cellules Python.

Les notebooks ne lancent pas d'entraînement : ils relisent results/experiments_log.csv,
results/runs/ et models/ (produits par scripts/run_phase4.py) et enregistrent les
figures dans results/figures/ pour les slides.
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
# Une expérience relancée avec une config différente : on garde seulement la plus récente.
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
# 04a — Diagnostic des baselines (Phase 3)

Ce notebook analyse les baselines **B1 (DQN)** et **B2 (PPO)** de la phase 2 pour en tirer
des **hypothèses testables** (« on observe X, on pense que c'est dû à Y, donc on teste Z »).
Il complète l'entrée D10 de `DECISIONS.md` et sert de point de départ au plan de la phase 4.

Aucun entraînement ici : on relit le journal (`results/experiments_log.csv`), les courbes
(`results/runs/`) et les modèles (`models/`) produits par `scripts/run_phase4.py R0`.

**Protocole** (D11) : 6 mois de validation walk-forward × 3 seeds = 18 runs par algorithme.
Les 3 premiers mois (folds 1-3) baissent tous ; les folds 4 et 6 montent (+4,3 %, +8,7 %).
"""),
        code(SETUP),
        md("## 1. Les marchés de validation et les références naïves"),
        code('''
market = log[log.algo == "Buy & Hold"].groupby("fold")["portfolio_return"].mean().reindex(FOLDS)
naive = log[log.exp_id == "B0"].pivot_table(index="algo", columns="fold", values="portfolio_return").reindex(columns=FOLDS)
naive["moyenne"] = naive.mean(axis=1)
naive
'''),
        md("## 2. Résultats des baselines sur les 6 mois"),
        code('''
base = log[log.exp_id.isin(["B1", "B2"])].copy()
table = base.pivot_table(index="algo", columns="fold", values="portfolio_return", aggfunc="mean").reindex(columns=FOLDS)
table["moyenne"] = table.mean(axis=1)
table.loc["Buy & Hold"] = list(market) + [market.mean()]
table
'''),
        code('''
compare_experiments("R0", [], ref_runs=plan.REFERENCE_RUNS["R0"])[["n_runs", "mean", "std", "sharpe", "max_drawdown", "n_trades", "stuck"]]
'''),
        md("""
### Constat 1 — le résultat n'est que « position fixe × direction du marché »

Si l'agent garde la même position tout le mois, son rendement vaut à peu près
`position × rendement du marché`. Le graphique compare le rendement réel de chaque run à
cette prédiction : si les points tombent sur la diagonale, il n'y a aucune stratégie.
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
    ax.set_xlabel("position dominante × rendement du marché")
    ax.set_ylabel("rendement réel de l'agent")
    ax.set_title(f"{algo} : 18 runs (6 mois × 3 seeds)")
fig.colorbar(sc, ax=axes, label="position dominante")
plt.savefig(FIG / "diag_fixed_position.png", bbox_inches="tight")
plt.show()
print("Part des runs bloqués (≥ 95 % du temps sur une position) :")
print(base.groupby("algo")["share"].apply(lambda s: (s >= 0.95).mean()))
print("Corrélation rendement réel / prédiction position fixe :")
print({a: round(np.corrcoef(d.predicted, d.portfolio_return)[0, 1], 3) for a, d in base.groupby("algo")})
'''),
        code('''
# Quelle position fixe chaque run a-t-il apprise ? (une ligne par algo × seed, une colonne par mois)
base.pivot_table(index=["algo", "seed"], columns="fold", values="dominant").reindex(columns=FOLDS)
'''),
        md("""
### Constat 2 — courbes d'apprentissage : pas de convergence, validation instable

À gauche : rendement des épisodes d'entraînement (1 an chacun). À droite : rendement sur le
mois de validation, mesuré tous les 10 000 pas. Une validation qui saute d'un extrême à
l'autre signale un agent qui bascule d'une position fixe à une autre.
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
    axes[row, 0].set_title(f"{algo} — rendement des épisodes d'entraînement")
    axes[row, 1].set_title(f"{algo} — rendement validation pendant l'entraînement")
    axes[row, 0].set_ylabel("rendement")
axes[0, 1].legend(fontsize=7, ncol=2)
axes[1, 0].set_xlabel("pas"); axes[1, 1].set_xlabel("pas")
plt.tight_layout(); plt.savefig(FIG / "diag_learning_curves.png", bbox_inches="tight"); plt.show()
'''),
        code('''
# Instabilité : amplitude des rendements de validation au cours de la 2e moitié de l'entraînement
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
### Constat 3 — un signal d'apprentissage minuscule

DQN : loss et Q moyen. PPO : entropie (ln 5 ≈ 1,61 = politique uniforme), loss du critic, KL.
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
for ax, t in zip(axes, ["DQN loss (log)", "DQN Q moyen", "PPO entropie", "PPO loss du critic (log)"]):
    ax.set_title(t); ax.set_xlabel("pas")
plt.tight_layout(); plt.savefig(FIG / "diag_losses.png", bbox_inches="tight"); plt.show()
'''),
        code('''
ds = load_dataset("base", verbose=False)
r = np.log(ds.train["close"]).diff().dropna()
print(f"Reward horaire (log-rendement, position 1) : moyenne {r.mean():.2e}, écart-type {r.std():.2e}, "
      f"|r| médian {r.abs().median():.2e}")
print("Échelle des features de base sur le train (avant normalisation) :")
ds.train[ds.features].describe().T[["mean", "std", "min", "max"]]
'''),
        md("""
### Constat 4 — la décision ne dépend pas de l'état du marché

Pour un modèle entraîné, on calcule les Q-values (DQN) ou les probabilités d'action (PPO)
sur toutes les heures du mois de validation, à position de départ fixée. On compare :
- la variation **entre états** (écart-type d'une même action d'une heure à l'autre),
- l'écart **entre actions** (écart moyen entre la meilleure et les autres).

Si la première est bien plus petite que la seconde, l'argmax est le même partout : l'agent
ignore le marché.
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
        obs, _, done, trunc, _ = env.step(1)  # position fixe (hors marché) pour isoler l'effet du marché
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
    return {"algo": algo, "fold": fold, "seed": seed, "variation entre états": between_states,
            "écart entre actions": between_actions, "ratio": between_actions / between_states,
            "part de l'action la plus choisie": argmax_share}

rows = [state_dependence(e, a, f, s, ds) for e, a in [("B1", "DQN"), ("B2", "PPO")]
        for f in FOLDS for s in (0, 1, 2) if (C.MODELS_DIR / f"{e}_{a}_{f}_seed{s}.pt").exists()]
sd = pd.DataFrame(rows)
sd.groupby("algo")[["variation entre états", "écart entre actions", "ratio", "part de l'action la plus choisie"]].median()
'''),
        md("""
### Constat 5 — en entraînement, l'agent trade beaucoup et paie les frais

Nombre de changements de position par épisode d'entraînement (1 an) et rendement de ces
épisodes. Le contraste avec la validation (≈ 1 trade) vient de l'exploration (ε-greedy pour
DQN, politique stochastique pour PPO).
"""),
        code('''
rows = []
for exp, algo in [("B1", "DQN"), ("B2", "PPO")]:
    for (fold, seed), lg in load_run_logs(exp, algo).items():
        e = lg["episodes"]
        last = e.iloc[-1]
        rows.append({"algo": algo, "fold": fold, "seed": seed, "trades dernier épisode": last["n_trades"],
                     "rendement dernier épisode": last["portfolio_return"],
                     "faillites": int(e["bankrupt"].sum())})
pd.DataFrame(rows).drop(columns=["fold", "seed"]).groupby("algo").agg(["median", "min", "max"])
'''),
        md("""
### Constat 6 — régime de marché : le train est une année de baisse

Le train (1 an) baisse de 46 % ; la position fixe apprise reflète surtout cette tendance
moyenne (short ou hors marché). Le test (17/08 → 16/09/2026) monte de 21 % (D5).
"""),
        code('''
dom = base.groupby(["algo", "dominant"]).size().unstack(fill_value=0)
dom
'''),
        md("""
## 3. Hypothèses → expériences

| # | On observe… | On pense que c'est dû à… | Donc on teste… |
|---|---|---|---|
| H1 | Loss DQN ~1e-5, Q moyen ~0,1, loss du critic PPO ~1e-5 ; les Q-values varient à peine d'un état à l'autre | rewards horaires de l'ordre de 1e-3 : les gradients sont minuscules par rapport au bruit d'initialisation | **E1** reward ×100 |
| H2 | `open/high/low` ≈ 1,00 ± 0,004 ; volume entre 0 et 1 ; positions entre −1 et 2 | features d'échelles très différentes, presque constantes pour le réseau | **E3** z-score (stats du train) |
| H3 | une seule trajectoire d'un an, toujours depuis le même point ; ~20 épisodes en tout | peu de diversité de départs, l'agent revoit toujours la même séquence | **E5** épisodes de 720 h à départ aléatoire |
| H4 | décision identique quelle que soit l'heure (constat 4) | l'état (5 features d'une seule heure) ne contient pas d'information de tendance ni de mémoire | **E2** features multi-horizons, **E4** mémoire (features décalées) |
| H5 | positions extrêmes (−1, 2) apprises, gros drawdowns ; en entraînement, 1 000 à 5 000 trades/an | levier et short amplifient bruit et frais ; l'exploration paie des frais à chaque heure | **E6** espace d'actions réduit, **E7** pénalité de trading, **E8** reward ajusté du risque |
| H6 | la position fixe apprise suit la tendance du train (−46 %) | une seule année de baisse en train : biais short dangereux pour un test haussier (+21 %) | **E16** 3 ans de train, **E6b** long only |

Ordre : E1, E3, E5 d'abord (étape 1, rapides et probablement décisives), puis les
expériences d'état / actions / reward sur la référence R1 (étape 2), puis les réglages
propres à chaque algorithme sur R2 (étape 3). Voir `DECISIONS.md` D11-D12 et `04b_experiments.ipynb`.
"""),
    ]
    return cells


def experiments():
    cells = [
        md("""
# 04b — Expériences d'optimisation (Phase 4)

Chaque expérience change **une seule chose** par rapport à une configuration de référence
(voir `src/plan.py` et `DECISIONS.md` D12). Toutes sont évaluées sur **6 mois de validation
× 3 seeds = 18 runs** par algorithme, avec les mêmes métriques.

Lecture des tableaux (`compare_experiments`) :
- `mean ± std` : rendement moyen sur les 18 runs et dispersion ;
- `delta` : gain moyen **apparié** (même mois, même seed) par rapport à la référence ;
- `t` : delta / erreur standard. |t| < 1 → dans le bruit des seeds, pas une vraie différence ;
- `win_rate` : part des 18 runs où l'expérience bat la référence ;
- `stuck` : part des runs bloqués sur une position (≥ 95 % du temps) ;
- `sharpe`, `max_drawdown`, `n_trades` : moyennes.

Les entraînements sont lancés par `scripts/run_phase4.py` ; ce notebook relit les résultats.
"""),
        code(SETUP),
        code('''
COLS = ["n_runs", "mean", "std", "delta", "t", "win_rate", "sharpe", "max_drawdown", "n_trades", "stuck"]

def show(ref, exps, algos=("DQN", "PPO"), **kw):
    ref_runs = plan.REFERENCE_RUNS.get(ref)
    out = compare_experiments(ref, exps, algos=algos, ref_runs=ref_runs, **kw)[COLS]
    labels = {e: plan.EXPERIMENTS[e]["label"] for e in exps if e in plan.EXPERIMENTS}
    out.insert(0, "changement", [labels.get(i[1], "référence") for i in out.index])
    return out

def bar(ref, exps, title, fname, algos=("DQN", "PPO")):
    t = compare_experiments(ref, exps, algos=algos, ref_runs=plan.REFERENCE_RUNS.get(ref)).reset_index()
    fig, axes = plt.subplots(1, len(algos), figsize=(6 * len(algos), 3.6), squeeze=False)
    for ax, algo in zip(axes[0], algos):
        d = t[t.algo == algo]
        colors = ["#888888"] + ["#2a7ab9" if x > 0 else "#c0392b" for x in d["delta"].iloc[1:]]
        ax.bar(d["exp_id"], d["mean"] * 100, yerr=d["std"] * 100 / np.sqrt(d["n_runs"]), color=colors, capsize=3)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"{algo}"); ax.set_ylabel("rendement moyen validation (%)")
    fig.suptitle(title); plt.tight_layout(); plt.savefig(FIG / fname, bbox_inches="tight"); plt.show()
'''),
        md("## Étape 1 — signal, échelle et épisodes (référence R0 = baselines B1 / B2)"),
        code('show("R0", ["E1", "E3", "E5"])'),
        code('bar("R0", ["E1", "E3", "E5"], "Étape 1 vs baseline", "stage1.png")'),
        md("""
**Lecture (D13)** : aucun changement seul ne passe t ≥ 1 sur le rendement, mais E1 (DQN) et E3 (PPO)
débloquent les agents (colonne `stuck`). Ils tradent alors beaucoup et les frais mangent le gain.
→ **R1 = R0 + E1 + E3**.
"""),
        md("## Étape 2 — état, actions, reward, horizon (référence R1 = reward ×100 + normalisation)"),
        code('STAGE2 = ["E2", "E4a", "E4b", "E5r", "E6a", "E6b", "E7a", "E7b", "E8a", "E8b", "E9a", "E9b", "E16"]\nshow("R1", STAGE2)'),
        code('bar("R1", STAGE2, "Étape 2 vs R1", "stage2.png")'),
        md("## Étape 3 — réglages propres à chaque algorithme (référence R2)"),
        code('STAGE3_DQN = ["E10", "E11", "E10E11", "E14a", "E14b", "E14c"]\nshow("R2", STAGE3_DQN, algos=("DQN",))'),
        code('STAGE3_PPO = ["E12a", "E12b", "E13a", "E13b", "E14a", "E14b", "E14c", "E17a", "E17b", "E15b"]\nshow("R2", STAGE3_PPO, algos=("PPO",))'),
        md("""
**Lecture (D15)** : Double DQN et PER n'aident pas (ensemble : t = −2,7) ; les gros réseaux tradent
deux fois plus ; le **dropout** est le seul changement favorable aux deux algos (trades ÷ 2, Sharpe ↑).
"""),
        code('bar("R2", STAGE3_DQN, "Étape 3 DQN vs R2", "stage3_dqn.png", algos=("DQN",))'),
        code('bar("R2", STAGE3_PPO, "Étape 3 PPO vs R2", "stage3_ppo.png", algos=("PPO",))'),
        md("""
## Confirmation des candidats sur 5 seeds × 6 mois = 30 runs

Les candidats sont relancés avec des identifiants neufs (C*). C0p / C0d = R2 relancé (témoins).
"""),
        code('show("C0p", ["C1p", "C2p", "C3p", "C4p"], algos=("PPO",))'),
        code('show("C0d", ["C1d"], algos=("DQN",))'),
        md("""
**Lecture (D15)** : avec 5 seeds, l'écart R2 PPO / E2 seul vu avec 3 seeds disparaît (bruit de seeds).
→ **R3 = R2 + dropout 0,1** pour les deux algos (runs C1d / C1p).
"""),
        md("## Robustesse : R3 mois par mois contre Buy & Hold"),
        code('''
r3 = {a: log[(log.exp_id == e) & (log.algo == a)] for a, e in plan.REFERENCE_RUNS["R3"].items()}
month = pd.DataFrame({f"{a} R3": d.groupby("fold").portfolio_return.mean() for a, d in r3.items()})
month["Buy & Hold"] = r3["PPO"].groupby("fold").market_return.mean()
for a, d in r3.items():
    month[f"{a} bat B&H (part des seeds)"] = d.assign(w=d.portfolio_return > d.market_return).groupby("fold").w.mean()
ax = month[["DQN R3", "PPO R3", "Buy & Hold"]].mul(100).plot.bar(figsize=(9, 3.6), color=["#c98a2b", "#2a7ab9", "#888888"])
ax.axhline(0, color="k", lw=0.6); ax.set_ylabel("rendement du mois (%)"); ax.set_title("R3 vs Buy & Hold, mois de validation")
plt.tight_layout(); plt.savefig(FIG / "robustness_months.png", bbox_inches="tight"); plt.show()
month.round(3)
'''),
        code('''
d, p_ = (r3[a].set_index(["fold", "seed"]).portfolio_return.sort_index() for a in ("DQN", "PPO"))
diff = d - p_
print(f"DQN − PPO : {diff.mean():+.2%}, t = {diff.mean() / diff.std() * np.sqrt(len(diff)):.2f}, DQN gagne {(diff > 0).mean():.0%} des paires")
for a, s_ in (("DQN", d), ("PPO", p_)):
    m = r3[a].set_index(["fold", "seed"]).market_return.sort_index()
    print(f"{a} : médiane {s_.median():+.2%}, pire {s_.min():+.2%}, bat B&H {(s_ > m).mean():.0%}, runs perdants {(s_ < 0).mean():.0%}")
'''),
        md("""
**Choix final (D16)** : **PPO R3**. L'avantage moyen de DQN n'est pas significatif et vient du mois de krach ;
PPO est plus régulier (bat le marché 2 mois sur 3), avec un drawdown plus faible et sans levier.
Il est ré-entraîné sur train + validation en ensemble de 5 seeds par `scripts/final_train.py`.
"""),
        md("## Récapitulatif : baseline → R1 → R2 → R3 sur les 6 mois"),
        code('''
from src.utils import read_log
# R3 = runs C1d / C1p (5 seeds) ; les autres étapes ont 3 seeds
chain = {"DQN": ["B1", "R1", "R2", "C1d"], "PPO": ["B2", "R1", "R2", "C1p"]}
rows = []
for algo, ids in chain.items():
    for e in ids:
        d = log[(log.exp_id == e) & (log.algo == algo)]
        if len(d):
            rows.append({"algo": algo, "étape": {"C1d": "R3", "C1p": "R3"}.get(e, e), "rendement moyen": d.portfolio_return.mean(),
                         "std": d.portfolio_return.std(), "sharpe": d.sharpe.mean(),
                         "max drawdown": d.max_drawdown.mean(), "trades / mois": d.n_trades.mean()})
mk = log[log.algo == "Buy & Hold"].portfolio_return.mean()
print(f"Buy & Hold moyen sur les 6 mois : {mk:+.2%}")
pd.DataFrame(rows).set_index(["algo", "étape"])
'''),
    ]
    return cells


for name, builder in [("04a_diagnostic.ipynb", diagnostic), ("04b_experiments.ipynb", experiments)]:
    nb = nbf.v4.new_notebook()
    nb.cells = builder()
    nb.metadata["kernelspec"] = {"name": "projet-rl", "display_name": "Python (projet-rl)", "language": "python"}
    nbf.write(nb, ROOT / "notebooks" / name)
    print("écrit", name)
