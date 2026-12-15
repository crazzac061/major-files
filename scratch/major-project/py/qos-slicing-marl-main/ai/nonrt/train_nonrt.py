"""Non-RT layer: Transformer-PPO that sets the intent weights w_A1 every NONRT_EVERY Near-RT steps
(10 s), on top of a FROZEN trained Near-RT agent (SAC-CTDE, single SAC or DDQN).

    # 1. the Near-RT agent must have seen varying intents in training, otherwise it ignores w_A1:
    python -m ai.train --algo sac_ctde --randomize-wa1 --out runs/wa1 ...
    # 2. sensitivity check: does the Near-RT agent react to w_A1 at all?
    python -m ai.nonrt.train_nonrt --mode sens --near runs/wa1/sac_ctde/seed0
    # 3. train the Non-RT policy (mock: 600 s cyclic episodes = 60 decisions)
    python -m ai.nonrt.train_nonrt --mode train --near runs/wa1/sac_ctde/seed0 --out runs/nonrt
    # 4. evaluate it against fixed equal intent, e.g. on ns-3 (traffic phases repeat every 50 s)
    python -m ai.nonrt.train_nonrt --mode eval --backend ns3 --near ... --policy runs/nonrt/policy.pt \
        --ndec 10 --sim-args "--shareBudget=1.5 --uePlacement=cell --cellRadius=80 --slaUrllcMs=2 --embbScale=0.3"

On ns-3 one decision = 10 s of simulated time (~3.5 min wall), so training there is expensive:
train on the mock, evaluate (or briefly fine-tune with --mode train --init) on ns-3.
"""
import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import shlex
import time
from pathlib import Path

import numpy as np
import torch

from ai.spec import K_DIM, KHAT_DIM, NONRT_EVERY, OBS_DIM
from ai.envs.slice_env import SliceEnv
from ai.rl.agents import ALGOS, make_agent
from ai.rl.normalizer import RunningNorm
from ai.rl.lstm_pred import TrafficPredictor
from ai.reward import sla_met
from ai.nonrt.transformer_ppo import NonRTPolicy, window_features, ppo_update, gae, FEAT, WIN

SUB = NONRT_EVERY                                   # Near-RT steps per Non-RT decision (10 s)
WA1_IDX = slice(K_DIM + KHAT_DIM, K_DIM + KHAT_DIM + 3)
EQUAL = [1 / 3, 1 / 3, 1 / 3]

# ns-3 traffic for the Non-RT layer: (phaseSpec "start:urllcMs:embbMbps:mmtcMs/...", cycle s).
#   default  proposal Table 5.3 (50 s cycle); the best intent hardly changes over time.
#   shift    the stressed slice changes every 20 s (uRLLC 2.5x -> eMBB 2.4x -> mMTC 10x), so the
#            intent that serves the SLA best should change too: the case a 10 s controller is for.
TRAFFIC = {"default": ("", 50),
           "shift": ("0:0.4:50:100/20:1:120:100/40:1:50:10", 60)}


def set_traffic(env, a, name):
    """Point the ns-3 backend at a traffic profile (takes effect at the next reset)."""
    if a.backend != "ns3":
        return
    spec, cyc = TRAFFIC[name]
    env.backend.sim_args = shlex.split(a.sim_args) + [f"--phaseCycleS={cyc}"] + \
        ([f"--phaseSpec={spec}"] if spec else [])


def ep_traffic(a, i):
    """Traffic of the i-th episode of a batch: --traffic mix alternates default / shift."""
    return ["default", "shift"][i % 2] if a.traffic == "mix" else a.traffic


def algo_of(d):
    for x in ALGOS:
        if x in str(d):
            return x
    return "sac_ctde"


def load_near(d, ck="best", algo=None):
    """Frozen Near-RT agent + its normaliser and LSTM predictor from a training seed dir."""
    algo = algo or algo_of(d)
    ag = make_agent(algo); ag.load(f"{d}/{ck}.pt")
    nm = RunningNorm(OBS_DIM); nm.load(f"{d}/norm.npz")
    pr = TrafficPredictor()
    lp = Path(f"{d}/lstm_{ck}.pt")
    if lp.exists():
        pr.net.load_state_dict(torch.load(lp)); pr.ready = True
    # w_A1 is constant (1/3) unless the agent was trained with --randomize-wa1; the normaliser
    # then keeps std = 1 for it and the agent never learned to react to the intent.
    if np.allclose(nm.std[WA1_IDX], 1.0) and np.allclose(nm.mean[WA1_IDX], 1 / 3, atol=1e-3):
        print(f"WARNING: {d} was trained without --randomize-wa1; it will ignore the Non-RT intent")
    return ag, nm, pr, algo


def make_env(a, pr):
    steps = a.ndec * SUB
    if a.backend == "mock":
        from ai.envs.mock_backend import MockBackend
        return SliceEnv(MockBackend(cyclic=True, budget=a.budget), predictor=pr, steps=steps)
    from ai.envs.ns3_backend import Ns3Backend
    env = SliceEnv(Ns3Backend(sim_args=[], out_dir=f"{a.out}/ns3", episode_steps=steps),
                   predictor=pr, steps=steps)
    set_traffic(env, a, ep_traffic(a, 0))
    return env


# ---- parallel ns-3 rollouts (train mode): one simulation per worker process
_W = {}


def _winit(args):
    a = argparse.Namespace(**args)
    torch.set_num_threads(1)
    ag, nm, pr, _ = load_near(a.near, a.ck, a.algo)
    a.out = f"{a.out}/w{os.getpid()}"
    _W.update(a=a, ag=ag, nm=nm, env=make_env(a, pr), pol=NonRTPolicy())


def _wrun(job):
    """job = (policy state_dict or None, seed, traffic, kind): kind train | det | fixed."""
    sd, seed, traffic, kind = job
    W = _W
    set_traffic(W["env"], W["a"], traffic)
    if sd is not None:
        W["pol"].load_state_dict(sd)
    kw = dict(fixed=EQUAL) if kind == "fixed" else dict(policy=W["pol"], det=(kind == "det"))
    e = run_ep(W["env"], W["ag"], W["nm"], seed, W["a"].ndec, sla_w=W["a"].sla_weight, **kw)
    e["traffic"], e["seed"] = traffic, seed
    return e


def run_ep(env, ag, nm, seed, ndec, policy=None, fixed=None, det=False, sla_w=0.0):
    obs, _ = env.reset(seed=seed)
    hist = [np.zeros(FEAT, np.float32)] * WIN
    X, Z, LP, V, R, sc, sf, W = [], [], [], [], [], [], [], []
    for n in range(ndec):
        x = torch.tensor(np.array(hist[-WIN:]))
        if fixed is not None:
            w = np.asarray(fixed, np.float32)
        else:
            with torch.no_grad():
                if det:
                    mu, _, v = policy(x[None]); w = torch.softmax(mu, -1)[0].numpy()
                else:
                    wt, z, lp, v = policy.sample(x[None]); w = wt[0].numpy()
                    X.append(x); Z.append(z[0]); LP.append(lp[0]); V.append(float(v[0]))
        env.set_w_a1(w); W.append(w)
        kp, cs = [], []
        for _ in range(SUB):
            obs, _, _, _, info = env.step((ag.act(nm(obs), det=True) + 1) / 2)
            kp.append(info["kpi"]); cs.append(info["c"])
        cs = np.array(cs)                                    # (100, 3 gNB, 3 slice)
        f_sla = float(np.mean([sla_met(c) for c in cs]))
        R.append(float(cs.mean()) + sla_w * f_sla); sc.append(cs.mean((0, 1))); sf.append(f_sla)
        hist.append(window_features(np.array(kp)))
    fin = getattr(env.backend, "finish_episode", None)
    if fin:
        fin()
    last_v = 0.0
    if policy is not None and fixed is None and not det:
        with torch.no_grad():
            last_v = float(policy(torch.tensor(np.array(hist[-WIN:]))[None])[2][0])
    return dict(mean_c=float(np.mean(sc)), sla=float(np.mean(sf)), slice_c=np.mean(sc, 0),
                w=np.array(W), X=X, Z=Z, LP=LP, V=V, R=R, last_v=last_v,
                dec_sla=[round(x, 4) for x in sf], dec_c=np.array(sc).round(5).tolist())


def summary(eps):
    s3 = np.mean([x["slice_c"] for x in eps], 0)
    return dict(mean_c=float(np.mean([x["mean_c"] for x in eps])), sla=float(np.mean([x["sla"] for x in eps])),
                c_urllc=float(s3[0]), c_embb=float(s3[1]), c_mmtc=float(s3[2]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--near", default="runs/wa1/sac_ctde/seed0", help="Near-RT training seed dir")
    p.add_argument("--algo", default=None, help="Near-RT algorithm (default: from the --near path)")
    p.add_argument("--ck", default="best")
    p.add_argument("--mode", choices=["sens", "train", "eval"], default="train")
    p.add_argument("--backend", choices=["mock", "ns3"], default="mock")
    p.add_argument("--sim-args", default=""); p.add_argument("--budget", type=float, default=1.0)
    p.add_argument("--ndec", type=int, default=60, help="Non-RT decisions per episode (x 10 s)")
    p.add_argument("--iters", type=int, default=30); p.add_argument("--eps", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=5); p.add_argument("--eval-eps", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--policy", default=None, help="trained policy.pt (eval mode, or --init)")
    p.add_argument("--init", action="store_true", help="train mode: start from --policy")
    p.add_argument("--sla-weight", type=float, default=0.0,
                   help="Non-RT reward per decision = mean compliance + w * fraction of SLA-met steps")
    p.add_argument("--eval-seeds", default=None,
                   help="comma list of evaluation seed indices (default 0..eval_eps-1); lets ns-3 runs go in parallel")
    p.add_argument("--which", choices=["both", "policy", "fixed"], default="both", help="eval mode: what to run")
    p.add_argument("--cases", default=None, help="sens mode: comma list of case names (default all)")
    p.add_argument("--traffic", choices=["default", "shift", "mix"], default="default",
                   help="ns-3 traffic profile (mix: train episodes alternate default / shift)")
    p.add_argument("--fixed-w", default=None, help="eval mode: comma weights of the fixed reference (default equal)")
    p.add_argument("--workers", type=int, default=1, help="train mode on ns-3: parallel simulations")
    p.add_argument("--out", default="runs/nonrt")
    a = p.parse_args()
    torch.set_num_threads(2); torch.manual_seed(a.seed); np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(f"{a.out}/args.json", "w"), indent=1)
    ag, nm, pr, algo = load_near(a.near, a.ck, a.algo)
    env = make_env(a, pr)
    idx = [int(k) for k in a.eval_seeds.split(",")] if a.eval_seeds else range(a.eval_eps)
    ev_seeds = [9_200_000 + k for k in idx]
    tag = f"_s{a.eval_seeds.replace(',', '-')}" if a.eval_seeds else ""

    if a.mode == "sens":
        cases = [("equal", EQUAL), ("urllc-heavy", [.6, .2, .2]),
                 ("embb-heavy", [.2, .6, .2]), ("mmtc-heavy", [.2, .2, .6])]
        if a.cases:
            cases = [c for c in cases if c[0] in a.cases.split(",")]
        rows = []
        for name, w in cases:
            t0 = time.time()
            E = [run_ep(env, ag, nm, sd, a.ndec, fixed=w) for sd in ev_seeds]
            s = summary(E)
            rows.append({"case": name, "traffic": a.traffic, **s,
                         "eps": [dict(seed=sd, sla=x["sla"], dec_sla=x["dec_sla"], dec_c=x["dec_c"])
                                 for sd, x in zip(ev_seeds, E)]})
            print(f"{name:12s} " + "  ".join(f"{k} {v:.3f}" for k, v in s.items()) + f"  ({time.time()-t0:.0f}s)", flush=True)
        ctag = f"_{a.cases.replace(',', '-')}" if a.cases else ""
        json.dump(rows, open(f"{a.out}/sensitivity{ctag}{tag}.json", "w"), indent=1)
        return

    pol = NonRTPolicy()
    if a.policy and (a.mode == "eval" or a.init):
        pol.load_state_dict(torch.load(a.policy))

    if a.mode == "eval":
        res = {"backend": a.backend, "near": a.near, "algo": algo, "policy": a.policy,
               "seeds": list(ev_seeds), "ndec": a.ndec, "traffic": a.traffic}
        if a.which in ("both", "policy"):
            P = [run_ep(env, ag, nm, sd, a.ndec, policy=pol, det=True) for sd in ev_seeds]
            res["nonrt"] = summary(P)
            res["nonrt_eps"] = [dict(seed=sd, mean_c=x["mean_c"], sla=x["sla"], dec_sla=x["dec_sla"])
                                for sd, x in zip(ev_seeds, P)]
            res["mean_w"] = np.mean([x["w"].mean(0) for x in P], 0).round(3).tolist()
            res["w_trace"] = [x["w"].round(3).tolist() for x in P]
        if a.which in ("both", "fixed"):
            fw = [float(x) for x in a.fixed_w.split(",")] if a.fixed_w else EQUAL
            res["fixed_w"] = fw
            F = [run_ep(env, ag, nm, sd, a.ndec, fixed=fw) for sd in ev_seeds]
            res["fixed_equal"] = summary(F)
            res["fixed_eps"] = [dict(seed=sd, mean_c=x["mean_c"], sla=x["sla"], dec_sla=x["dec_sla"])
                                for sd, x in zip(ev_seeds, F)]
        print(json.dumps({k: v for k, v in res.items() if k != "w_trace"}, indent=1))
        wtag = "" if a.which == "both" else f"_{a.which}"
        json.dump(res, open(f"{a.out}/eval_{a.backend}{wtag}{tag}.json", "w"), indent=1)
        return

    opt = torch.optim.Adam(pol.parameters(), a.lr)
    if a.backend == "ns3" and a.workers > 1:
        if hasattr(env.backend, "close"):
            env.backend.close()
        return train_parallel(a, pol, opt, ev_seeds)
    log, best = [], -1.0
    for it in range(1, a.iters + 1):
        t0 = time.time(); X, Z, LP, ADV, RET, tc, ts = [], [], [], [], [], [], []
        for i in range(a.eps):
            e = run_ep(env, ag, nm, 1_000_000 + it * 100 + i, a.ndec, policy=pol, sla_w=a.sla_weight)
            adv, ret = gae(e["R"], e["V"], e["last_v"])
            X += e["X"]; Z += e["Z"]; LP += e["LP"]; ADV += list(adv); RET += list(ret)
            tc.append(e["mean_c"]); ts.append(e["sla"])
        ppo_update(pol, opt, (torch.stack(X), torch.stack(Z), torch.stack(LP),
                              torch.tensor(np.array(ADV), dtype=torch.float32),
                              torch.tensor(np.array(RET), dtype=torch.float32)))
        row = dict(it=it, train_mean_c=float(np.mean(tc)), train_sla=float(np.mean(ts)), sec=round(time.time() - t0))
        if it % a.eval_every == 0 or it == a.iters:
            P = summary([run_ep(env, ag, nm, sd, a.ndec, policy=pol, det=True) for sd in ev_seeds])
            F = summary([run_ep(env, ag, nm, sd, a.ndec, fixed=EQUAL) for sd in ev_seeds])
            row.update(eval_mean_c=P["mean_c"], eval_sla=P["sla"], fixed_mean_c=F["mean_c"], fixed_sla=F["sla"])
            torch.save(pol.state_dict(), f"{a.out}/policy_last.pt")
            score = P["mean_c"] + a.sla_weight * P["sla"]
            if score > best:
                best = score; torch.save(pol.state_dict(), f"{a.out}/policy.pt")
        log.append(row); print(row, flush=True)
        json.dump(log, open(f"{a.out}/log.json", "w"), indent=1)
    if hasattr(env.backend, "close"):
        env.backend.close()



def train_parallel(a, pol, opt, ev_seeds):
    """PPO on ns-3 with a.workers simulations at once. Every iteration: a.eps episodes (traffic per
    ep_traffic). Every eval_every iterations: the deterministic policy on every (eval seed, traffic);
    the fixed-equal reference on the same episodes is run once at the start."""
    ctx = mp.get_context("spawn")
    tr = ["default", "shift"] if a.traffic == "mix" else [a.traffic]
    ev_jobs = [(sd, t) for t in tr for sd in ev_seeds]
    state = lambda: {k: v.detach().clone() for k, v in pol.state_dict().items()}
    logf = f"{a.out}/log.json"
    log = json.load(open(logf)) if os.path.exists(logf) and os.path.exists(f"{a.out}/policy_last.pt") else []
    if log:                                                  # resume after a crash / reboot
        pol.load_state_dict(torch.load(f"{a.out}/policy_last.pt"))
        if os.path.exists(f"{a.out}/opt_last.pt"):
            opt.load_state_dict(torch.load(f"{a.out}/opt_last.pt"))
        print(f"resuming after iteration {log[-1]['it']}", flush=True)
    best = max([r["eval_score"] for r in log if "eval_score" in r], default=-1.0)

    def ev_summary(E):
        out = {}
        for t in tr:
            x = [e for e in E if e["traffic"] == t]
            out[t] = dict(mean_c=float(np.mean([e["mean_c"] for e in x])),
                          sla=float(np.mean([e["sla"] for e in x])))
        return out

    with cf.ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=_winit,
                                initargs=(vars(a),)) as ex:
        ref_f = f"{a.out}/fixed_ref.json"
        if os.path.exists(ref_f):
            ref = json.load(open(ref_f))
        else:
            F = list(ex.map(_wrun, [(None, sd, t, "fixed") for sd, t in ev_jobs]))
            ref = ev_summary(F)
            json.dump(ref, open(ref_f, "w"), indent=1)
        print("fixed-equal reference", ref, flush=True)
        if not log:                                          # the starting policy, iteration 0
            E = ev_summary(list(ex.map(_wrun, [(state(), sd, t, "det") for sd, t in ev_jobs])))
            sc = float(np.mean([E[t]["mean_c"] + a.sla_weight * E[t]["sla"] for t in tr]))
            log.append(dict(it=0, eval=E, eval_score=sc)); best = sc
            torch.save(pol.state_dict(), f"{a.out}/policy.pt")
            print(log[-1], flush=True)
        for it in range(log[-1]["it"] + 1, a.iters + 1):
            t0 = time.time(); sd = state()
            jobs = [(sd, 1_000_000 + it * 100 + i, ep_traffic(a, i), "train") for i in range(a.eps)]
            EP = list(ex.map(_wrun, jobs))
            X, Z, LP, ADV, RET = [], [], [], [], []
            for e in EP:
                adv, ret = gae(e["R"], e["V"], e["last_v"])
                X += e["X"]; Z += e["Z"]; LP += e["LP"]; ADV += list(adv); RET += list(ret)
            ppo_update(pol, opt, (torch.stack(X), torch.stack(Z), torch.stack(LP),
                                  torch.tensor(np.array(ADV), dtype=torch.float32),
                                  torch.tensor(np.array(RET), dtype=torch.float32)))
            row = dict(it=it, train={t: dict(sla=float(np.mean([e["sla"] for e in EP if e["traffic"] == t])),
                                              mean_c=float(np.mean([e["mean_c"] for e in EP if e["traffic"] == t])))
                                      for t in tr},
                       mean_w=np.mean([e["w"].mean(0) for e in EP], 0).round(3).tolist())
            if it % a.eval_every == 0 or it == a.iters:
                E = ev_summary(list(ex.map(_wrun, [(state(), sd_, t, "det") for sd_, t in ev_jobs])))
                sc = float(np.mean([E[t]["mean_c"] + a.sla_weight * E[t]["sla"] for t in tr]))
                row.update(eval=E, eval_score=sc)
                if sc > best:
                    best = sc; torch.save(pol.state_dict(), f"{a.out}/policy.pt")
            torch.save(pol.state_dict(), f"{a.out}/policy_last.pt")
            torch.save(opt.state_dict(), f"{a.out}/opt_last.pt")
            row["sec"] = round(time.time() - t0)
            log.append(row); print(row, flush=True)
            json.dump(log, open(logf, "w"), indent=1)


if __name__ == "__main__":
    main()
