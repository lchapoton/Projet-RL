"""Phase 5: final training + generation of eval/evaluation_results.csv.

    python scripts/final_train.py --dry-run          # 1) check on validation (does not touch the test)
    python scripts/final_train.py                    # 2) final training + SINGLE evaluation on the test

What the script does (DECISIONS.md, D1 and D16):
1. Takes the chosen configuration (by default the final reference in src/plan.py for the chosen algo).
2. Retrains the agent on train + validation (17/08/2025 -> 16/08/2026), with several seeds.
   Normalisation is recomputed on that same data, never on the test.
3. Combines the seeds into an ensemble (mean of probabilities for PPO, of Q-values for DQN):
   the result no longer depends on a lucky seed, without picking one by looking at the test.
4. Runs evaluate_agent ONCE (exact copy of the notebook) on the test env configured as in
   the provided notebook, and writes eval/evaluation_results.csv.

--dry-run mode: same pipeline, but trained on the training set only and evaluated on validation
(file eval/dry_run_results.csv). Run it first to check that everything works.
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

# Final choice (D16): updated after step 3 / the confirmation of R3.
FINAL_REF = "R3"
FINAL_ALGO = "PPO"


class EnsembleAgent:
    """Combines several agents trained with different seeds.

    PPO: mean of action probabilities. DQN: mean of Q-values.
    Others: majority vote. Exposes choose_action_eval as required by the assignment.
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
    """Trains one agent (one process per seed). No evaluation env during training."""
    torch.set_num_threads(1)
    AgentCls, _ = AGENTS[job["algo"]]
    set_seed(job["seed"])
    env = make_env(job["train"], **job["env_kwargs"])
    agent = AgentCls(obs_dim(env), env.action_space.n, job["agent_config"], seed=job["seed"])
    t0 = time.time()
    agent.train(env, job["total_steps"], eval_env=None, verbose=False)
    print(f"  seed {job['seed']} trained in {(time.time() - t0) / 60:.1f} min", flush=True)
    return agent


def main():
    from scripts.run_phase4 import agent_config  # same config conversion as the experiments

    p = argparse.ArgumentParser()
    p.add_argument("--ref", default=FINAL_REF, help="reference in src/plan.py (R0..R3) or experiment (E..)")
    p.add_argument("--algo", default=FINAL_ALGO, choices=list(AGENTS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--dry-run", action="store_true", help="train -> validation, does not touch the test")
    p.add_argument("--render", action="store_true", help="also save the render logs (eval/render_logs)")
    p.add_argument("--steps", type=int, default=None, help="override the number of steps (quick tests only)")
    args = p.parse_args()

    cfg = (plan.reference_config(args.ref, args.algo) if args.ref in plan.REFERENCE_DELTAS
           else plan.experiment_config(args.ref, args.algo))
    data_cfg = dict(cfg["data"])
    normalize = data_cfg.pop("normalize")
    ds = load_dataset(**data_cfg, normalize=False, verbose=False)

    # Training / evaluation data depending on the mode
    if args.dry_run:
        train, target, label = ds.train, ds.val, "VALIDATION (dry run)"
        csv_path = C.EVAL_DIR / "dry_run_results.csv"
    else:
        train, target, label = ds.train_full, ds.test, "TEST (final evaluation)"
        csv_path = C.EVAL_DIR / "evaluation_results.csv"
    if normalize:  # statistics computed on the training data only
        norm = Normalizer().fit(train)
        train, target = norm.transform(train), norm.transform(target)
    assert train.index.max() < target.index.min(), "leak: training and evaluation overlap"

    env_kwargs = dict(cfg["env"])
    positions = env_kwargs.get("positions", C.POSITIONS)
    steps = cfg.get("bc_steps", 20_000) if args.algo == "BC" else cfg["total_steps"]
    steps = args.steps or steps
    print(f"Config {args.ref} / {args.algo} : {json.dumps(cfg, default=str)}")
    print(f"Training on {train.index.min():%Y-%m-%d} -> {train.index.max():%Y-%m-%d} "
          f"({len(train)} h), {len(args.seeds)} seeds, {steps:,} steps each")

    jobs = [{"algo": args.algo, "seed": s, "train": train, "env_kwargs": env_kwargs,
             "agent_config": agent_config(args.algo, cfg.get(args.algo, {})), "total_steps": steps}
            for s in args.seeds]
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=mp.get_context("spawn")) as pool:
        agents = list(pool.map(_train, jobs))
    ensemble = EnsembleAgent(agents)
    model_dir = C.MODELS_DIR / ("final_dry_run" if args.dry_run else "final") / f"{args.ref}_{args.algo}"
    ensemble.save(model_dir)
    print(f"Models saved in {model_dir.relative_to(ROOT)}")

    # Quick check: the ensemble reloads and choose_action_eval works
    reloaded = EnsembleAgent.load(model_dir, args.algo)
    env_check = make_env(target, positions=positions)
    obs, _ = env_check.reset(seed=0)
    assert reloaded.choose_action_eval(obs) == ensemble.choose_action_eval(obs)

    # Official evaluation: env configured as in the notebook, evaluate_agent unchanged
    print(f"\n=== Evaluation on {label}: {target.index.min():%Y-%m-%d} -> {target.index.max():%Y-%m-%d} "
          f"({len(target)} h)")
    C.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    env_eval = make_official_eval_env(target, positions=positions)
    results = evaluate_agent(ensemble, env_eval, num_episodes=10, render=args.render, csv_path=csv_path,
                             renderer_logs_dir=C.EVAL_DIR / "render_logs")
    print(results.to_string(index=False))

    # Additional metrics (initial position 0, deterministic) for the slides
    hist = run_episode(ensemble, make_env(target, positions=positions))
    metrics = compute_metrics(hist)
    hist.to_csv(C.EVAL_DIR / ("dry_run_history.csv" if args.dry_run else "final_history.csv"))
    save_json({"ref": args.ref, "algo": args.algo, "seeds": args.seeds, "config": cfg, "metrics": metrics},
              C.EVAL_DIR / ("dry_run_summary.json" if args.dry_run else "final_summary.json"))
    print(f"\nReturn {metrics['portfolio_return']:+.2%} (market {metrics['market_return']:+.2%}) | "
          f"Sharpe {metrics['sharpe']:.2f} | max drawdown {metrics['max_drawdown']:.1%} | "
          f"trades {metrics['n_trades']} | positions {metrics['position_distribution']}")
    print(f"File written: {csv_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
