"""Train one learned controller (SAC-CTDE, single-agent SAC or DDQN) on the mock or ns-3 backend.

    python -m ai.train --algo sac_ctde --backend mock --seed 0 --episodes 100
    python -m ai.train --algo sac_ctde --backend ns3 --seed 0 --episodes 60 --start 5000 \
        --eval-every 10 --eval-eps 2 --sim-args "--embbScale=0.6 --shareBudget=1.5"

Output in <out>/<algo>/seed<k>/: tensorboard events, warm_buffer.npz, norm.npz, best.pt, last.pt,
lstm_best.pt, lstm_last.pt, train_log.csv, summary.json and ckpt/ (for --resume).
On ns-3 every episode is one run of the simulator; its CSVs go to <run>/ns3/{train,eval}/.
"""
import argparse
import json
import os
import shlex

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from ai.spec import EPISODE_STEPS, NONRT_EVERY, OBS_DIM, SPEC_VERSION
from ai.envs.mock_backend import MockBackend
from ai.envs.slice_env import SliceEnv
from ai.rl.replay import Replay
from ai.rl.normalizer import RunningNorm
from ai.rl.lstm_pred import TrafficPredictor
from ai.rl.agents import ALGOS, make_agent
from ai.baselines import heuristic_action, random_action
from ai.evaluate import run_episode, sac_policy
from ai.rl.residual import Residual, ResidualPolicy
from ai.reward import sla_met

REWARD_SCALE = 1.0
TRAIN_SEED_BASE, WARM_SEED_OFFSET, EVAL_SEED_BASE = 100_000, 50_000, 9_000_000


def make_backend(a, tag):
    if a.backend == "mock":
        return MockBackend(traffic=a.traffic if tag == "train" else (a.eval_traffic or a.traffic))
    from ai.envs.ns3_backend import Ns3Backend
    return Ns3Backend(sim_args=shlex.split(a.sim_args), out_dir=f"{a.run_dir}/ns3/{tag}",
                      sim_bin=a.sim_bin, timeout_s=a.ns3_timeout, keep_logs=True)


def set_traffic(env, a, ep):
    """Mock traffic of training episode ep: --mix-default share of the fixed 4-phase pattern, the
    rest --traffic at the curriculum strength (ramps from --curr-start to 1 over --curriculum episodes)."""
    b = env.backend
    if a.backend != "mock" or not hasattr(b, "strength"):
        return
    b.traffic = "default" if np.random.rand() < a.mix_default else a.traffic
    b.strength = 1.0 if a.curriculum <= 0 else min(1.0, a.curr_start + (1 - a.curr_start) * ep / a.curriculum)


def collect(env, buf, n, fn, seed0, bonus=0.0, wa1_alpha=None, res=None, a=None):
    """Warm-start buffer. With wa1_alpha the intent is re-drawn every NONRT_EVERY steps, as in training,
    so the normaliser and the critic see varied w_A1 from the start. With res (residual control) the
    executed action is the heuristic plus a small random correction, and the buffer stores the correction."""
    ep = 0
    while buf.size < n:
        if hasattr(fn, "reset"):
            fn.reset()
        if a is not None:
            set_traffic(env, a, 0)
        obs, _ = env.reset(seed=seed0 + ep); ep += 1
        if res is not None:
            res.reset()
        env.set_w_a1(np.ones(3) / 3)
        for t in range(EPISODE_STEPS):
            if wa1_alpha and t % NONRT_EVERY == 0:
                env.set_w_a1(np.random.dirichlet([wa1_alpha] * 3))
            if res is not None:
                act = np.clip(np.random.normal(0, 0.15, (3, len(res.beta))), -1, 1).astype(np.float32)
                a01 = res(obs, act)
            else:
                a01 = fn(obs); act = a01 * 2 - 1
            obs2, r, _, tr, inf = env.step(a01)
            buf.add(obs, act, r.sum() * REWARD_SCALE + bonus * float(sla_met(inf["c"])), obs2)
            obs = obs2
            if buf.size >= n or tr:
                break
    fin = getattr(env.backend, "finish_episode", None)
    if fin:
        fin()


# ---------------------------------------------------------------- checkpoint / resume
def save_ckpt(d, agent, buf, norm, pred, state):
    os.makedirs(d, exist_ok=True)
    agent.save(f"{d}/agent.pt"); buf.save(f"{d}/replay.npz"); norm.save(f"{d}/norm.npz")
    torch.save({"net": pred.net.state_dict(), "opt": pred.opt.state_dict(), "eps": pred.eps,
                "ready": pred.ready}, f"{d}/lstm.pt")
    state = {**state, "np_rng": np.random.get_state()[1].tolist(), "np_pos": int(np.random.get_state()[2])}
    json.dump(state, open(f"{d}/state.tmp", "w")); os.replace(f"{d}/state.tmp", f"{d}/state.json")


def load_ckpt(d, agent, buf, norm, pred):
    agent.load(f"{d}/agent.pt"); buf.load(f"{d}/replay.npz"); norm.load(f"{d}/norm.npz")
    p = torch.load(f"{d}/lstm.pt", weights_only=False)
    pred.net.load_state_dict(p["net"]); pred.opt.load_state_dict(p["opt"])
    pred.eps, pred.ready = p["eps"], p["ready"]
    st = json.load(open(f"{d}/state.json"))
    np.random.set_state(("MT19937", np.array(st.pop("np_rng"), np.uint32), st.pop("np_pos"), 0, 0.0))
    return st


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=ALGOS, default="sac_ctde")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--warm", choices=["heuristic", "random", "mixed"], default="heuristic",
                   help="warm-start data: heuristic actions, uniform random actions, or half of each")
    p.add_argument("--bc-steps", type=int, default=0,
                   help="sac_ctde: behaviour-cloning steps of the actors on the heuristic warm-start data")
    p.add_argument("--critic-warmup", type=int, default=0,
                   help="sac_ctde: critic-only updates after behaviour cloning, before RL starts")
    p.add_argument("--start", type=int, default=5000, help="warm-start transitions (heuristic/random)")
    p.add_argument("--randomize-wa1", action="store_true")
    p.add_argument("--wa1-alpha", type=float, default=4.0,
                   help="Dirichlet concentration of the random intents (1 = uniform over the simplex)")
    p.add_argument("--kappa", type=float, default=0.0, help="intent-weighted shortfall penalty (ai/reward.py)")
    p.add_argument("--power-gate", type=float, default=None,
                   help="energy penalty only while every slice of the gNB has c >= this (ai/reward.py)")
    p.add_argument("--residual", action="store_true",
                   help="sac_ctde: learn a correction to the heuristic's action (ai/rl/residual.py)")
    p.add_argument("--mix-default", type=float, default=0.0,
                   help="mock: share of training episodes on the fixed 4-phase pattern, the rest on --traffic")
    p.add_argument("--curriculum", type=int, default=0,
                   help="mock: episodes over which the 'random' traffic strength ramps up to 1 (0 = off)")
    p.add_argument("--curr-start", type=float, default=0.2, help="initial randomisation strength")
    p.add_argument("--select", choices=["ret", "sla"], default="ret",
                   help="best.pt by evaluation return or by strict SLA-met rate")
    p.add_argument("--backend", choices=["mock", "ns3"], default="mock")
    p.add_argument("--traffic", default="default",
                   help="mock traffic profile (ai/envs/traffic_scenarios.py): default | random (domain randomisation)")
    p.add_argument("--eval-traffic", default=None,
                   help="profile of the checkpoint-selection episodes (default: --traffic); "
                        "'mix' alternates default and random")
    p.add_argument("--sim-args", default="", help='extra slicing-sim options, e.g. "--embbScale=0.6"')
    p.add_argument("--sim-bin", default=None, help="slicing-sim program (default: build/ ...)")
    p.add_argument("--ns3-timeout", type=float, default=900, help="s without a message from ns-3")
    p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--bonus", type=float, default=0.0)
    p.add_argument("--gamma", type=float, default=0.9); p.add_argument("--batch", type=int, default=256)
    p.add_argument("--updates-per-step", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=5); p.add_argument("--eval-eps", type=int, default=5)
    p.add_argument("--out", default="runs/exp"); p.add_argument("--resume", action="store_true")
    p.add_argument("--init-from", default=None,
                   help="seed dir of a finished run (e.g. on mock): start from its best.pt, norm.npz "
                        "and lstm_best.pt (sim-to-sim transfer, then fine-tune on this backend)")
    p.add_argument("--threads", type=int, default=1, help="torch threads (keep 1 for parallel seeds)")
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    np.random.seed(a.seed); torch.manual_seed(a.seed)
    a.run_dir = out = f"{a.out}/{a.algo}/seed{a.seed}"; os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(f"{out}/args.json", "w"), indent=1)
    tb = SummaryWriter(out)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    pred = TrafficPredictor()
    if a.residual and a.algo != "sac_ctde":
        raise SystemExit("--residual is implemented for sac_ctde only")
    if a.residual and (a.init_from or a.bc_steps):
        raise SystemExit("--residual starts at the heuristic already: no --init-from / --bc-steps")
    ev_mix = a.eval_traffic == "mix"
    if ev_mix:
        a.eval_traffic = "default"
    env = SliceEnv(make_backend(a, "train"), predictor=pred, kappa=a.kappa, power_gate=a.power_gate)
    env_ev = SliceEnv(make_backend(a, "eval"), predictor=pred, kappa=a.kappa, power_gate=a.power_gate)
    res = Residual() if a.residual else None
    buf, norm = Replay(), RunningNorm(OBS_DIM)
    agent = make_agent(a.algo, lr=a.lr, gamma=a.gamma, device=dev, bonus=a.bonus)

    ck = f"{out}/ckpt"
    if a.resume and os.path.exists(f"{ck}/state.json"):
        st = load_ckpt(ck, agent, buf, norm, pred)
        ep0, gstep, best = st["episode"], st["gstep"], st["best"]
        print(f"resumed at episode {ep0} (gstep {gstep}, best {best:.1f})")
    else:
        wa = a.wa1_alpha if a.randomize_wa1 else None
        s0 = a.seed * TRAIN_SEED_BASE + WARM_SEED_OFFSET
        if a.warm == "mixed":                   # first half heuristic, second half random
            collect(env, buf, a.start // 2, heuristic_action, seed0=s0, bonus=a.bonus, wa1_alpha=wa)
            n_heur = buf.size
            collect(env, buf, a.start, random_action, seed0=s0 + 25_000, bonus=a.bonus, wa1_alpha=wa)
        elif res is not None:
            collect(env, buf, a.start, None, seed0=s0, bonus=a.bonus, wa1_alpha=wa, res=res, a=a)
            n_heur = 0
        else:
            fn = heuristic_action if a.warm == "heuristic" else random_action
            collect(env, buf, a.start, fn, seed0=s0, bonus=a.bonus, wa1_alpha=wa, a=a)
            n_heur = buf.size if a.warm == "heuristic" else 0
        buf.save(f"{out}/warm_buffer.npz")
        if a.init_from:                        # keep the source normaliser: the weights expect it
            agent.load(f"{a.init_from}/best.pt"); norm.load(f"{a.init_from}/norm.npz")
            lp = f"{a.init_from}/lstm_best.pt"
            if os.path.exists(lp):
                pred.net.load_state_dict(torch.load(lp)); pred.ready = True
            print(f"initialised from {a.init_from}")
        else:
            norm.fit(buf.o[:buf.size].reshape(-1, OBS_DIM))
        norm.save(f"{out}/norm.npz")
        if (a.bc_steps or a.critic_warmup) and a.algo != "sac_ctde":
            raise SystemExit("--bc-steps / --critic-warmup are implemented for sac_ctde only")
        if a.bc_steps and n_heur:               # imitate the heuristic part of the buffer
            for k in range(a.bc_steps):
                idx = np.random.randint(0, n_heur, a.batch)
                l = agent.bc_step(torch.as_tensor(norm(buf.o[idx]), device=dev), torch.as_tensor(buf.a[idx], device=dev))
                if k % 500 == 0 or k == a.bc_steps - 1:
                    print(f"bc step {k}: mse {l:.4f}", flush=True)
        for k in range(a.critic_warmup):
            s = agent.update(buf.sample(a.batch, norm, dev), critic_only=True)
            if k % 500 == 0 or k == a.critic_warmup - 1:
                print(f"critic warm-up {k}: loss {s['critic']:.4f} q {s['q']:.2f}", flush=True)
        ep0, gstep, best = 0, 0, -1e9
        open(f"{out}/train_log.csv", "w").write("episode,gstep,train_ret,train_sla,eval_ret,eval_sla\n")

    log = open(f"{out}/train_log.csv", "a")
    try:
        for ep in range(ep0, a.episodes):
            set_traffic(env, a, ep)
            obs, _ = env.reset(seed=a.seed * TRAIN_SEED_BASE + ep)       # training seeds
            if res is not None:
                res.reset()
            env.set_w_a1(np.ones(3) / 3); seq, ret, sla = [], 0.0, []
            for t in range(EPISODE_STEPS):
                if a.randomize_wa1 and t % NONRT_EVERY == 0:
                    env.set_w_a1(np.random.dirichlet([a.wa1_alpha] * 3))
                act = agent.act(norm(obs))
                obs2, r, _, trunc, info = env.step(res(obs, act) if res is not None else (act + 1) / 2)
                buf.add(obs, act, r.sum() * REWARD_SCALE + a.bonus * float(sla_met(info["c"])), obs2)
                seq.append(env.last_k6.copy()); sla.append(sla_met(info["c"]))
                obs, ret, gstep = obs2, ret + r.sum(), gstep + 1
                for _ in range(a.updates_per_step):
                    s = agent.update(buf.sample(a.batch, norm, dev))
                if gstep % 100 == 0:
                    for k, v in s.items():
                        tb.add_scalar(f"train/{k}", v, gstep)
                if trunc:
                    break
            if getattr(env.backend, "finish_episode", None):
                env.backend.finish_episode()
            tb.add_scalar("train/episode_return", ret, ep)
            tb.add_scalar("train/sla_rate", float(np.mean(sla)), ep)
            pred.add_episode(np.array(seq)); l = pred.train(steps=100)
            if l is not None:
                tb.add_scalar("train/lstm_mse", l, ep)

            ev_ret = ev_sla = float("nan")
            if (ep + 1) % a.eval_every == 0 or ep + 1 == a.episodes:     # held-out evaluation seeds
                ev = []
                for k in range(a.eval_eps):
                    if ev_mix:                                    # alternate fixed pattern / random
                        env_ev.backend.traffic = "default" if k % 2 == 0 else "random"
                    pol = ResidualPolicy(agent, norm) if res is not None else sac_policy(agent, norm)
                    ev.append(run_episode(env_ev, pol, EVAL_SEED_BASE + k))
                m = {k: float(np.mean([e[k] for e in ev])) for k in ev[0]}
                for k, v in m.items():
                    tb.add_scalar(f"eval/{k}", v, ep)
                ev_ret, ev_sla = m["ret"], m["sla_rate"]
                print(f"[{a.algo} s{a.seed}] ep {ep+1:3d} train_ret {ret:8.1f} "
                      f"eval_ret {ev_ret:8.1f} sla {ev_sla:.3f}", flush=True)
                agent.save(f"{out}/last.pt"); torch.save(pred.net.state_dict(), f"{out}/lstm_last.pt")
                score = ev_sla if a.select == "sla" else ev_ret
                if score > best:
                    best = score; agent.save(f"{out}/best.pt")
                    torch.save(pred.net.state_dict(), f"{out}/lstm_best.pt")
            # checkpoint at every evaluation; on ns-3 after every episode too (one episode ~ 1 h of work)
            if a.backend == "ns3" or not np.isnan(ev_ret):
                save_ckpt(ck, agent, buf, norm, pred, {"episode": ep + 1, "gstep": gstep, "best": best})
            log.write(f"{ep+1},{gstep},{ret:.4f},{np.mean(sla):.4f},{ev_ret:.4f},{ev_sla:.4f}\n"); log.flush()
    finally:
        env.backend.close() if hasattr(env.backend, "close") else None
        env_ev.backend.close() if hasattr(env_ev.backend, "close") else None
        log.close(); tb.close()
    json.dump({"algo": a.algo, "best_eval_ret": best, "episodes": a.episodes, "spec": SPEC_VERSION},
              open(f"{out}/summary.json", "w"))


if __name__ == "__main__":
    main()
