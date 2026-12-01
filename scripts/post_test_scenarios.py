"""Analyse post-test (DECISIONS.md, D17) : trois scénarios évalués sur un NOUVEAU test jamais vu.

    python scripts/post_test_scenarios.py              # A0, A, B, C
    python scripts/post_test_scenarios.py --only SB    # un seul scénario

Contexte : l'évaluation officielle (17/08 -> 16/09/2026) donne −17,5 % contre +21,1 % pour le
marché. Ce résultat reste celui du projet (eval/evaluation_results.csv, inchangé). Tout ce qui
suit est fait APRÈS l'avoir vu ; pour ne pas choisir sur ce mois-là, on évalue sur des données
que personne n'a encore regardées : 17/09 -> 01/12/2026 (« nouveau test »).

Scénarios (fixés avant de lancer quoi que ce soit, voir src/plan.py) :
    A0 : le modèle rendu (R3 PPO, entraîné jusqu'au 16/08/2026), rejoué tel quel sur le nouveau test
    SA : même recette, ré-entraînée sur l'année qui précède le nouveau test
    SB : R3 PPO entraîné sur 2 ans (hausses, stagnations, baisses)
    SC : SB en long only (positions [0, 1])

Pour chaque scénario : ensemble de 5 seeds entraîné sur train + validation (normalisation
recalculée sur ces données), puis evaluate_agent (copie du notebook) une fois sur le nouveau
test, et le détail mois par mois. Résultats dans eval/post_test/.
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
        # Exactement la config rendue, mais on charge les données jusqu'au 01/12 :
        # train + validation s'arrêtent toujours au 17/08/2026 (début du test officiel).
        cfg = plan.reference_config("R3", "PPO")
        cfg["data"] = {**cfg["data"], "test_start": str(C.EVAL_START.date()), "test_end": plan.POST_TEST["test_end"]}
        return cfg, "A0 : modèle rendu (R3 PPO, train jusqu'au 16/08/2026), rejoué tel quel"
    return plan.experiment_config(sid, "PPO"), plan.EXPERIMENTS[sid]["label"]


def run_scenario(sid: str, seeds: list[int], jobs: int) -> list[dict]:
    cfg, label = scenario_config(sid)
    data_cfg = dict(cfg["data"])
    data_cfg.pop("normalize")
    ds = load_dataset(**data_cfg, normalize=False, verbose=False)
    train = ds.train_full
    test_all = ds.test
    norm = Normalizer().fit(train)          # statistiques du train uniquement
    train, test_all = norm.transform(train), norm.transform(test_all)
    assert train.index.max() < NEW_TEST_START, "fuite : le train touche le nouveau test"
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
    windows = [("nouveau test", NEW_TEST_START, NEW_TEST_END)] + [
        (f"{a[5:]} -> {b[5:]}", pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")) for a, b in MONTHS]
    if sid == "A0":  # contrôle : le même modèle sur le mois officiel (rendu : −17,5 %)
        windows.append(("test officiel (contrôle)", C.EVAL_START, C.EVAL_END))
    for name, a, b in windows:
        df = test_all.loc[(test_all.index >= a) & (test_all.index < b)]
        hist = run_episode(ensemble, make_env(df, positions=positions))
        m = compute_metrics(hist)
        rows.append({"scenario": sid, "label": label, "fenetre": name, "debut": f"{a:%Y-%m-%d}",
                     "fin": f"{b:%Y-%m-%d}", "rendement": m["portfolio_return"], "marche": m["market_return"],
                     "sharpe": m["sharpe"], "max_drawdown": m["max_drawdown"], "trades": m["n_trades"],
                     "positions": m["position_distribution"]})
        if name == "nouveau test":
            hist.to_csv(OUT / f"{sid}_history.csv")
            # Évaluation au format de la consigne (10 épisodes, position initiale aléatoire)
            env_eval = make_official_eval_env(df, positions=positions)
            res = evaluate_agent(ensemble, env_eval, num_episodes=10, csv_path=OUT / f"{sid}_results.csv",
                                 renderer_logs_dir=OUT / "render_logs")
            rows[-1]["evaluate_agent_moyen"] = res["portfolio_return"].mean()
    for r in rows:
        print(f"  {r['fenetre']:<26} agent {r['rendement']:+7.2%} | marché {r['marche']:+7.2%} | "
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
    if path.exists() and set(args.only) != {"A0", "SA", "SB", "SC"}:   # mise à jour partielle
        old = pd.read_csv(path)
        table = pd.concat([old[~old.scenario.isin(args.only)], table], ignore_index=True)
    table.to_csv(path, index=False)
    save_json({"new_test": [str(NEW_TEST_START), str(NEW_TEST_END)], "seeds": args.seeds}, OUT / "meta.json")
    print(f"\nÉcrit : {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
