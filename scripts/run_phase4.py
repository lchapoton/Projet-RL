"""Runs experiments of the plan (src/plan.py) in parallel and records them in the log.

    python scripts/run_phase4.py R0                 # baselines B1/B2 on the 6 folds
    python scripts/run_phase4.py E1 E3 E5           # step 1
    python scripts/run_phase4.py R1 E2 E4a --algos PPO --jobs 6

An id can be an experiment (E...) or a reference (R0, R1...).
Each run writes one row in results/experiments_log.csv, its curves in
results/runs/<id>_<algo>/ and its model in models/.
"""
import os

# One thread per process (numpy/BLAS and torch): we parallelise over runs.
# Otherwise each worker starts its own threads and the machine is oversubscribed.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import sys
import time
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.dqn import DQNConfig  # noqa: E402
from src.agents.ppo import PPOConfig  # noqa: E402
from src.agents.bc import BCConfig  # noqa: E402
from src.data import load_dataset  # noqa: E402
from src.experiment import run_experiment  # noqa: E402
from src import plan  # noqa: E402

CONFIGS = {"DQN": DQNConfig, "PPO": PPOConfig, "BC": BCConfig}
N_FOLDS = 6  # voir DECISIONS.md, D11


def agent_config(algo: str, overrides: dict):
    cls = CONFIGS[algo]
    known = {f.name for f in fields(cls)}
    return cls(**{k: (tuple(v) if k == "hidden" else v) for k, v in overrides.items() if k in known})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ids", nargs="+")
    p.add_argument("--algos", nargs="+", default=["DQN", "PPO", "BC"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--folds", type=int, default=N_FOLDS)
    p.add_argument("--jobs", type=int, default=7)
    args = p.parse_args()

    for run_id in args.ids:
        if run_id in plan.REFERENCE_DELTAS:
            algos, note = plan.BOTH, f"reference {run_id}"
        else:
            exp = plan.EXPERIMENTS[run_id]
            algos, note = exp["algos"], f"{exp['label']} (vs {exp['ref']})"
        for algo in algos:
            if algo not in args.algos:
                continue
            cfg = (plan.reference_config(run_id, algo) if run_id in plan.REFERENCE_DELTAS
                   else plan.experiment_config(run_id, algo))
            ds = load_dataset(**cfg["data"], verbose=False)
            exp_id = plan.REFERENCE_RUNS.get(run_id, {}).get(algo, run_id)
            t0 = time.time()
            print(f"\n=== {exp_id} {algo} : {note}", flush=True)
            steps = cfg.get("bc_steps", 20_000) if algo == "BC" else cfg["total_steps"]
            run_experiment(exp_id, algo, ds, agent_config(algo, cfg.get(algo, {})),
                           total_steps=steps, seeds=tuple(args.seeds),
                           n_folds=args.folds, env_kwargs=dict(cfg["env"]),
                           notes=note, n_jobs=args.jobs)
            print(f"=== {exp_id} {algo} finished in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
