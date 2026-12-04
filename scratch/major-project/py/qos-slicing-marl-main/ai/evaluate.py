"""Run one evaluation episode with any controller (learned or baseline).

policy: obs (N_GNB, OBS_DIM) -> action01 (N_GNB, ACT_DIM) in [0, 1].
run_episode() returns the per-episode summary; with trace=True it also returns the per-step
trace (needed for the adversarial metrics and plots, see ai/analysis/metrics.py).
"""
import numpy as np
from ai.reward import sla_met
from ai.spec import STEP_MS


def jain(x):
    x = np.asarray(x, np.float64).ravel()
    return float(x.sum() ** 2 / (len(x) * (x ** 2).sum() + 1e-12))


def run_episode(env, policy, seed, w_a1=None, trace=False):
    if hasattr(policy, "reset"):                  # stateful controllers (BwpManager)
        policy.reset()
    obs, info0 = env.reset(seed=seed)
    env.set_w_a1(np.ones(3) / 3 if w_a1 is None else w_a1)
    sla, comp, ret, power, ho_steps = [], [], 0.0, [], []
    tr = dict(t=[], c=[], kpi=[], r=[], power=[], attack=[], act=[])
    while True:
        a01 = policy(obs)
        obs, r, _, trunc, info = env.step(a01)
        sla.append(sla_met(info["c"])); comp.append(info["c"].mean(0))   # per-slice mean over gNBs
        ret += r.sum(); power.append(info["power"].mean()); ho_steps.append(info["ho"].any())
        if trace:
            tr["t"].append(info.get("t_s", len(tr["t"]) * STEP_MS / 1000))
            tr["c"].append(info["c"]); tr["kpi"].append(info["kpi"]); tr["r"].append(r.sum())
            tr["power"].append(info["power"]); tr["act"].append(np.asarray(a01, np.float32))
            tr["attack"].append(float(info.get("attack", 0.0)))
        if trunc:
            break
    # ns-3 writes its CSVs when the program ends: finish the episode now so they can be read
    fin = getattr(env.backend, "finish_episode", None)
    if fin is not None:
        fin()
    comp = np.array(comp)
    m = dict(sla_rate=float(np.mean(sla)), ret=float(ret),
             c_urllc=float(comp[:, 0].mean()), c_embb=float(comp[:, 1].mean()),
             c_mmtc=float(comp[:, 2].mean()),
             jain_inter=jain(comp.mean(0)),
             mean_power=float(np.mean(power)),
             ho_rate=float(np.mean(ho_steps)))
    if not trace:
        return m
    tr = {k: np.asarray(v) for k, v in tr.items()}
    tr["prefix"] = getattr(env.backend, "last_prefix", None)
    return m, tr


def sac_policy(agent, norm):
    """Deterministic policy of any trained agent (SAC-CTDE, single SAC, DDQN)."""
    return lambda obs: (agent.act(norm(obs), det=True) + 1) / 2
