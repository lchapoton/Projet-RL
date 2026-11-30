"""Phase 5 : entraînement final + génération de eval/evaluation_results.csv.

    python scripts/final_train.py --dry-run          # 1) vérification sur la validation (ne touche pas au test)
    python scripts/final_train.py                    # 2) entraînement final + évaluation UNIQUE sur le test

Ce que fait le script (DECISIONS.md, D1 et D16) :
1. Prend la configuration retenue (par défaut la référence finale de src/plan.py pour l'algo choisi).
2. Ré-entraîne l'agent sur train + validation (17/08/2025 -> 16/08/2026), avec plusieurs seeds.
   La normalisation est recalculée sur ces mêmes données, jamais sur le test.
3. Combine les seeds en un ensemble (moyenne des probabilités pour PPO, des Q-values pour DQN) :
   le résultat ne dépend plus d'une seed chanceuse, sans avoir à en choisir une en regardant le test.
4. Lance UNE FOIS evaluate_agent (copie exacte du notebook) sur l'env de test configuré comme
   dans le notebook fourni, et écrit eval/evaluation_results.csv.

Mode --dry-run : même pipeline, mais entraîné sur le train seul et évalué sur la validation
(fichier eval/dry_run_results.csv). À lancer d'abord pour vérifier que tout tourne.
"""
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src import config as C, plan  # noqa: E402
from src.agents.common import flat_obs, obs_dim  # noqa: E402
from src.data import Normalizer, load_dataset  # noqa: E402
from src.envs import make_env, make_official_eval_env  # noqa: E402
from src.evaluation import compute_metrics, evaluate_agent, run_episode  # noqa: E402
from src.experiment import AGENTS  # noqa: E402
from src.utils import save_json, set_seed  # noqa: E402

# Choix final (D16) : mis à jour après l'étape 3 / la confirmation de R3.
FINAL_REF = "R3"
FINAL_ALGO = "PPO"


class EnsembleAgent:
    """Combine plusieurs agents entraînés avec des seeds différentes.

    PPO : moyenne des probabilités d'action. DQN : moyenne des Q-values.
    Autres : vote majoritaire. Expose choose_action_eval comme demandé par la consigne.
    """

    def __init__(self, agents: list):
        self.agents = agents

    @torch.no_grad()
    def choose_action_eval(self, state) -> int:
        a0 = self.agents[0]
        if hasattr(a0, "policy"):                       # PPO
            scores = np.mean([a.policy(state) for a in self.agents], axis=0)
        elif hasattr(a0, "q_values"):                   # DQN
            scores = np.mean([a.q_values(state) for a in self.agents], axis=0)
        else:                                           # vote
            scores = np.bincount([a.choose_action_eval(state) for a in self.agents],
                                 minlength=a0.n_actions)
        return int(np.argmax(scores))

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for a in self.agents:
            a.save(folder / f"seed{a.seed}.pt")

    @classmethod
    def load(cls, folder: Path, algo: str) -> "EnsembleAgent":
        AgentCls, _ = AGENTS[algo]
        return cls([AgentCls.load(p) for p in sorted(Path(folder).glob("seed*.pt"))])


def _train(job: dict):
    """Entraîne un agent (un processus par seed). Aucun env d'évaluation pendant l'entraînement."""
    torch.set_num_threads(1)
    AgentCls, _ = AGENTS[job["algo"]]
    set_seed(job["seed"])
    env = make_env(job["train"], **job["env_kwargs"])
    agent = AgentCls(obs_dim(env), env.action_space.n, job["agent_config"], seed=job["seed"])
    t0 = time.time()
    agent.train(env, job["total_steps"], eval_env=None, verbose=False)
    print(f"  seed {job['seed']} entraînée en {(time.time() - t0) / 60:.1f} min", flush=True)
    return agent


def main():
    from scripts.run_phase4 import agent_config  # même conversion de config que les expériences

    p = argparse.ArgumentParser()
    p.add_argument("--ref", default=FINAL_REF, help="référence de src/plan.py (R0..R3) ou expérience (E..)")
    p.add_argument("--algo", default=FINAL_ALGO, choices=list(AGENTS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--dry-run", action="store_true", help="train -> validation, ne touche pas au test")
    p.add_argument("--render", action="store_true", help="sauvegarde aussi les logs de rendu (eval/render_logs)")
    p.add_argument("--steps", type=int, default=None, help="surcharge du nombre de pas (tests rapides uniquement)")
    args = p.parse_args()

    cfg = (plan.reference_config(args.ref, args.algo) if args.ref in plan.REFERENCE_DELTAS
           else plan.experiment_config(args.ref, args.algo))
    data_cfg = dict(cfg["data"])
    normalize = data_cfg.pop("normalize")
    ds = load_dataset(**data_cfg, normalize=False, verbose=False)

    # Données d'entraînement / d'évaluation selon le mode
    if args.dry_run:
        train, target, label = ds.train, ds.val, "VALIDATION (dry run)"
        csv_path = C.EVAL_DIR / "dry_run_results.csv"
    else:
        train, target, label = ds.train_full, ds.test, "TEST (évaluation finale)"
        csv_path = C.EVAL_DIR / "evaluation_results.csv"
    if normalize:  # statistiques calculées uniquement sur les données d'entraînement
        norm = Normalizer().fit(train)
        train, target = norm.transform(train), norm.transform(target)
    assert train.index.max() < target.index.min(), "fuite : entraînement et évaluation se chevauchent"

    env_kwargs = dict(cfg["env"])
    positions = env_kwargs.get("positions", C.POSITIONS)
    steps = cfg.get("bc_steps", 20_000) if args.algo == "BC" else cfg["total_steps"]
    steps = args.steps or steps
    print(f"Config {args.ref} / {args.algo} : {json.dumps(cfg, default=str)}")
    print(f"Entraînement sur {train.index.min():%Y-%m-%d} -> {train.index.max():%Y-%m-%d} "
          f"({len(train)} h), {len(args.seeds)} seeds, {steps:,} pas chacune")

    jobs = [{"algo": args.algo, "seed": s, "train": train, "env_kwargs": env_kwargs,
             "agent_config": agent_config(args.algo, cfg.get(args.algo, {})), "total_steps": steps}
            for s in args.seeds]
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=mp.get_context("spawn")) as pool:
        agents = list(pool.map(_train, jobs))
    ensemble = EnsembleAgent(agents)
    model_dir = C.MODELS_DIR / ("final_dry_run" if args.dry_run else "final") / f"{args.ref}_{args.algo}"
    ensemble.save(model_dir)
    print(f"Modèles sauvegardés dans {model_dir.relative_to(ROOT)}")

    # Vérification rapide : l'ensemble recharge bien et choose_action_eval fonctionne
    reloaded = EnsembleAgent.load(model_dir, args.algo)
    env_check = make_env(target, positions=positions)
    obs, _ = env_check.reset(seed=0)
    assert reloaded.choose_action_eval(obs) == ensemble.choose_action_eval(obs)

    # Évaluation officielle : env configuré comme le notebook, fonction evaluate_agent inchangée
    print(f"\n=== Évaluation sur {label} : {target.index.min():%Y-%m-%d} -> {target.index.max():%Y-%m-%d} "
          f"({len(target)} h)")
    C.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    env_eval = make_official_eval_env(target, positions=positions)
    results = evaluate_agent(ensemble, env_eval, num_episodes=10, render=args.render, csv_path=csv_path,
                             renderer_logs_dir=C.EVAL_DIR / "render_logs")
    print(results.to_string(index=False))

    # Métriques complémentaires (position initiale 0, déterministe) pour les slides
    hist = run_episode(ensemble, make_env(target, positions=positions))
    metrics = compute_metrics(hist)
    hist.to_csv(C.EVAL_DIR / ("dry_run_history.csv" if args.dry_run else "final_history.csv"))
    save_json({"ref": args.ref, "algo": args.algo, "seeds": args.seeds, "config": cfg, "metrics": metrics},
              C.EVAL_DIR / ("dry_run_summary.json" if args.dry_run else "final_summary.json"))
    print(f"\nRendement {metrics['portfolio_return']:+.2%} (marché {metrics['market_return']:+.2%}) | "
          f"Sharpe {metrics['sharpe']:.2f} | max drawdown {metrics['max_drawdown']:.1%} | "
          f"trades {metrics['n_trades']} | positions {metrics['position_distribution']}")
    print(f"Fichier écrit : {csv_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
