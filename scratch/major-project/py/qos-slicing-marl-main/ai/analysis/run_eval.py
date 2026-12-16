"""Evaluate every controller on fresh seeds and write the comparison tables.

    # mock, all baselines + every trained model under runs/main/<algo>/seed*
    python -m ai.analysis.run_eval --run-dir runs/main
    # ns-3, 4 simulations in parallel, 3 seeds each
    python -m ai.analysis.run_eval --backend ns3 --run-dir runs/ns3 --seeds 3 --jobs 4 \
        --sim-args "--embbScale=0.6"
    # adversarial run (50 % of mMTC UEs x100 at t = 25 s)
    python -m ai.analysis.run_eval --backend ns3 --run-dir runs/ns3 --attack --out runs/eval_attack

Output (<out>/): episodes.csv (one row per controller x model x seed), summary.csv (mean and std
per controller over models), convergence.csv (learned controllers), traces/*.npz.
"""
import argparse
import json
import os
import shlex
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ai.spec import OBS_DIM
from ai.baselines import CONTROLLERS
from ai.evaluate import run_episode, sac_policy
from ai.analysis.metrics import attack_metrics, convergence, csv_metrics, load_train_logs

EVAL_SEED_BASE = 9_100_000      # fresh seeds, never used for training or checkpoint choice
ALGOS = ("sac_ctde", "sac_single", "ddqn")


def make_env(a, tag, predictor=None):
    from ai.envs.slice_env import SliceEnv
    if a.backend == "mock":
        from ai.envs.mock_backend import MockBackend
        return SliceEnv(MockBackend(adversarial=a.attack, budget=a.budget, traffic=a.traffic), predictor=predictor)
    from ai.envs.ns3_backend import Ns3Backend
    sim = shlex.split(a.sim_args)
    if a.attack:
        sim += [f"--attackTime={a.attack_time}", f"--attackFrac={a.attack_frac}",
                f"--attackMult={a.attack_mult}"]
    return SliceEnv(Ns3Backend(sim_args=sim, out_dir=f"{a.out}/ns3/{tag}"), predictor=predictor)


def load_learned(d, algo, ck):
    from ai.rl.agents import make_agent
    from ai.rl.normalizer import RunningNorm
    from ai.rl.lstm_pred import TrafficPredictor
    ag = make_agent(algo); ag.load(f"{d}/{ck}.pt")
    nm = RunningNorm(OBS_DIM); nm.load(f"{d}/norm.npz")
    pr = TrafficPredictor()
    lp = Path(f"{d}/lstm_{ck}.pt")
    if lp.exists():
        pr.net.load_state_dict(torch.load(lp)); pr.ready = True
    return ag, nm, pr


def job(a, ctrl, model_dir, seed):
    """One evaluation episode (runs in a worker process)."""
    torch.set_num_threads(1); np.random.seed(seed % 2**32)
    tag = f"{ctrl}_m{Path(model_dir).name if model_dir else 'none'}"
    if ctrl in CONTROLLERS:
        env, pol = make_env(a, tag), CONTROLLERS[ctrl]
    else:
        ag, nm, pr = load_learned(model_dir, ctrl, a.ck)
        args_f = Path(model_dir, "args.json")
        residual = args_f.exists() and json.load(open(args_f)).get("residual", False)
        if residual:                                   # correction on top of the heuristic
            from ai.rl.residual import ResidualPolicy
            pol = ResidualPolicy(ag, nm)
        else:
            pol = sac_policy(ag, nm)
        env = make_env(a, tag, predictor=pr)
    try:
        m, tr = run_episode(env, pol, seed, trace=True)
    finally:
        if hasattr(env.backend, "close"):
            env.backend.close()
    row = {"ctrl": ctrl, "model": Path(model_dir).name if model_dir else "-", "seed": seed, **m}
    if a.backend == "ns3" and tr.get("prefix"):
        try:
            row.update(csv_metrics(tr["prefix"]))
        except Exception as e:                      # keep the run, flag the missing CSV metrics
            row["csv_error"] = str(e)[:200]
    if a.attack:
        row.update(attack_metrics(tr, attack_t_s=a.attack_time))
    os.makedirs(f"{a.out}/traces", exist_ok=True)
    np.savez_compressed(f"{a.out}/traces/{tag}_s{seed}.npz",
                        **{k: v for k, v in tr.items() if isinstance(v, np.ndarray)})
    # per-episode result: a re-run of the same command skips this episode (resume after a crash)
    json.dump(row, open(f"{a.out}/traces/{tag}_s{seed}.json", "w"), default=float)
    return row


def done_row(a, ctrl, model_dir, seed):
    f = Path(a.out, "traces", f"{ctrl}_m{Path(model_dir).name if model_dir else 'none'}_s{seed}.json")
    return json.load(open(f)) if f.exists() else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["mock", "ns3"], default="mock")
    p.add_argument("--run-dir", default="runs/main", help="contains <algo>/seed*/ from ai.train")
    p.add_argument("--controllers", default="static,priority,heuristic,orion,random,sac_ctde,sac_single,ddqn")
    p.add_argument("--seeds", type=int, default=10); p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--ck", default="best"); p.add_argument("--max-models", type=int, default=0)
    p.add_argument("--sim-args", default=""); p.add_argument("--budget", type=float, default=1.0, help="mock only (same as training)")
    p.add_argument("--traffic", default="default", help="mock traffic profile (ai/envs/traffic_scenarios.py)")
    p.add_argument("--attack", action="store_true"); p.add_argument("--attack-time", type=float, default=25.0)
    p.add_argument("--attack-frac", type=float, default=0.5); p.add_argument("--attack-mult", type=float, default=100.0)
    p.add_argument("--out", default="runs/eval")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seeds = [EVAL_SEED_BASE + k for k in range(a.seeds)]

    tasks = []
    for c in a.controllers.split(","):
        c = c.strip()
        if c in CONTROLLERS:
            tasks += [(c, None, s) for s in seeds]
        elif c in ALGOS:
            dirs = sorted(d for d in Path(a.run_dir, c).glob("seed*") if (d / f"{a.ck}.pt").exists())
            if a.max_models:
                dirs = dirs[:a.max_models]
            if not dirs:
                print(f"[skip] no trained {c} models in {a.run_dir}/{c}/seed*/{a.ck}.pt")
            tasks += [(c, str(d), s) for d in dirs for s in seeds]
        else:
            raise SystemExit(f"unknown controller {c}")
    print(f"{len(tasks)} episodes on {a.backend}, {a.jobs} parallel")

    rows = [r for t in tasks if (r := done_row(a, *t)) is not None]
    if rows:
        print(f"resuming: {len(rows)} episodes already done")
    tasks = [t for t in tasks if done_row(a, *t) is None]
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            fut = {ex.submit(job, a, *t): t for t in tasks}
            for i, f in enumerate(as_completed(fut), 1):
                try:
                    rows.append(f.result())
                except Exception as e:
                    print(f"[fail] {fut[f]}: {e}")
                print(f"  {i}/{len(tasks)} done", flush=True)
    else:
        for i, t in enumerate(tasks, 1):
            try:
                rows.append(job(a, *t))
            except Exception as e:
                print(f"[fail] {t}: {e}")
            print(f"  {i}/{len(tasks)} done", flush=True)

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no episode finished")
    df.to_csv(f"{a.out}/episodes.csv", index=False)
    num = [c for c in df.columns if c not in ("ctrl", "model", "seed", "csv_error")
           and pd.api.types.is_numeric_dtype(df[c])]
    per_model = df.groupby(["ctrl", "model"])[num].mean().reset_index()
    summ = per_model.groupby("ctrl")[num].agg(["mean", "std"])
    summ.columns = [f"{x}_{y}" for x, y in summ.columns]
    summ.to_csv(f"{a.out}/summary.csv")
    show = [c for c in ("sla_rate", "ret", "jain_inter", "urllc_p99_ms", "embb_ue_mbps_mean",
                        "mmtc_drop", "jain_intra", "spectral_eff", "energy_eff_mbit_per_j",
                        "detect_latency_s", "recovery_s", "recovered") if c in num]
    print(per_model.groupby("ctrl")[show].mean().round(3).to_string())

    conv = []
    for c in ALGOS:
        logs = load_train_logs(Path(a.run_dir, c))
        if logs:
            _, s = convergence(logs)
            if s:
                conv.append({"ctrl": c, **s})
    if conv:
        pd.DataFrame(conv).to_csv(f"{a.out}/convergence.csv", index=False)
        print(pd.DataFrame(conv).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
