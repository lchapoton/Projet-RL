"""Post-test analysis (DECISIONS.md, D17): three scenarios evaluated on a NEW, never-seen test.

    python scripts/post_test_scenarios.py              # A0, A, B, C
    python scripts/post_test_scenarios.py --only SB    # a single scenario

Context: the official evaluation (17/08 -> 16/09/2026) gives −17.5% vs +21.1% for the
market. That result remains the project's result (eval/evaluation_results.csv, unchanged).
Everything below is done AFTER seeing it; to avoid choosing on that month, we evaluate on
data nobody has looked at yet: 17/09 -> 01/12/2026 ("new test").

Scenarios (fixed before running anything, see src/plan.py):
    A0: the submitted model (R3 PPO, trained until 16/08/2026), replayed as is on the new test
    SA: same recipe, retrained on the year before the new test
    SB: R3 PPO trained on 2 years (rises, flat periods, falls)
    SC: SB as long only (positions [0, 1])

For each scenario: 5-seed ensemble trained on train + validation (normalisation recomputed
on that data), then evaluate_agent (copy of the notebook) once on the new test, plus the
month-by-month detail. Results in eval/post_test/.
"""
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src import config as C, plan  # noqa: E402
from src.data import Normalizer, load_dataset  # noqa: E402
from src.envs import make_env, make_official_eval_env  # noqa: E402
from src.evaluation import compute_metrics, evaluate_agent, run_episode  # noqa: E402
from src.utils import save_json  # noqa: E402
from scripts.final_train import EnsembleAgent, _train  # noqa: E402
from scripts.run_phase4 import agent_config  # noqa: E402

NEW_TEST_START = pd.Timestamp(plan.POST_TEST["test_start"], tz="UTC")
NEW_TEST_END = pd.Timestamp(plan.POST_TEST["test_end"], tz="UTC")
OUT = C.EVAL_DIR / "post_test"
MONTHS = [("2026-09-17", "2026-10-17"), ("2026-10-17", "2026-11-17"), ("2026-11-17", "2026-12-01")]


def scenario_config(sid: str) -> tuple[dict, str]:
    if sid == "A0":
        # Exactly the submitted config, but data is loaded until 01/12:
        # train + validation still stop on 17/08/2026 (start of the official test).
        cfg = plan.reference_config("R3", "PPO")
        cfg["data"] = {**cfg["data"], "test_start": str(C.EVAL_START.date()), "test_end": plan.POST_TEST["test_end"]}
        return cfg, "A0: submitted model (R3 PPO, trained until 16/08/2026), replayed as is"
    return plan.experiment_config(sid, "PPO"), plan.EXPERIMENTS[sid]["label"]


def run_scenario(sid: str, seeds: list[int], jobs: int) -> list[dict]:
    cfg, label = scenario_config(sid)
    data_cfg = dict(cfg["data"])
    data_cfg.pop("normalize")
    ds = load_dataset(**data_cfg, normalize=False, verbose=False)
    train = ds.train_full
    test_all = ds.test
    norm = Normalizer().fit(train)          # training statistics only
    train, test_all = norm.transform(train), norm.transform(test_all)
    assert train.index.max() < NEW_TEST_START, "leak: the training data touches the new test"
    positions = cfg["env"].get("positions", C.POSITIONS)

    print(f"\n=== {sid} — {label}\nTrain {train.index.min():%Y-%m-%d} -> {train.index.max():%Y-%m-%d} "
          f"({len(train)} h), positions {positions}", flush=True)
    jobs_ = [{"algo": "PPO", "seed": s, "train": train, "env_kwargs": dict(cfg["env"]),
              "agent_config": agent_config("PPO", cfg.get("PPO", {})), "total_steps": cfg["total_steps"]}
             for s in seeds]
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as pool:
        ensemble = EnsembleAgent(list(pool.map(_train, jobs_)))
    ensemble.save(C.MODELS_DIR / "post_test" / sid)

    rows = []
    windows = [("new test", NEW_TEST_START, NEW_TEST_END)] + [
        (f"{a[5:]} -> {b[5:]}", pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")) for a, b in MONTHS]
    if sid == "A0":  # control: the same model on the official month (submitted: −17.5%)
        windows.append(("official test (control)", C.EVAL_START, C.EVAL_END))
    for name, a, b in windows:
        df = test_all.loc[(test_all.index >= a) & (test_all.index < b)]
        hist = run_episode(ensemble, make_env(df, positions=positions))
        m = compute_metrics(hist)
        rows.append({"scenario": sid, "label": label, "window": name, "start": f"{a:%Y-%m-%d}",
                     "end": f"{b:%Y-%m-%d}", "return": m["portfolio_return"], "market": m["market_return"],
                     "sharpe": m["sharpe"], "max_drawdown": m["max_drawdown"], "trades": m["n_trades"],
                     "positions": m["position_distribution"]})
        if name == "new test":
            hist.to_csv(OUT / f"{sid}_history.csv")
            # Evaluation in the assignment's format (10 episodes, random initial position)
            env_eval = make_official_eval_env(df, positions=positions)
            res = evaluate_agent(ensemble, env_eval, num_episodes=10, csv_path=OUT / f"{sid}_results.csv",
                                 renderer_logs_dir=OUT / "render_logs")
            rows[-1]["evaluate_agent_mean"] = res["portfolio_return"].mean()
    for r in rows:
        print(f"  {r['window']:<26} agent {r['return']:+7.2%} | market {r['market']:+7.2%} | "
              f"Sharpe {r['sharpe']:5.2f} | DD {r['max_drawdown']:5.1%} | trades {r['trades']:4d} | {r['positions']}")
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="+", default=["A0", "SA", "SB", "SC"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--jobs", type=int, default=5)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for sid in args.only for r in run_scenario(sid, args.seeds, args.jobs)]
    table = pd.DataFrame(rows)
    path = OUT / "summary.csv"
    if path.exists() and set(args.only) != {"A0", "SA", "SB", "SC"}:   # partial update
        old = pd.read_csv(path)
        table = pd.concat([old[~old.scenario.isin(args.only)], table], ignore_index=True)
    table.to_csv(path, index=False)
    save_json({"new_test": [str(NEW_TEST_START), str(NEW_TEST_END)], "seeds": args.seeds}, OUT / "meta.json")
    print(f"\nWritten: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
