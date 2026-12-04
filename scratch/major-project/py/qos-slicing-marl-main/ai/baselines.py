"""Non-learning controllers. All map obs (N_GNB, OBS_DIM) -> action01 (N_GNB, ACT_DIM).

KPI layout in obs[:, :12]: slice s -> [tput, delay, prb, drop] at s*4 + m (normalised).
"""
import numpy as np
from ai.spec import N_GNB, ACT_DIM


def _pack(w, p=1.0, beam=0.5):
    a = np.zeros((N_GNB, ACT_DIM), np.float32)
    a[:, :3] = w; a[:, 3] = p; a[:, 4:] = beam
    return a


def static_action(obs):    return _pack(np.ones((N_GNB, 3)) / 3)
def random_action(obs):    return np.random.rand(N_GNB, ACT_DIM).astype(np.float32)


def sla_deficit_action(obs):
    """Simple stateless rule: more weight to slices missing their SLA (old stand-in)."""
    k = obs[:, :12].reshape(N_GNB, 3, 4)
    deficit = np.maximum(0, 1 - k[..., 0]) + np.maximum(0, k[..., 1] - 1) + 0.2
    return _pack(deficit / deficit.sum(1, keepdims=True))


class BwpManager:
    """Port of the minor project's BWP Manager Algorithm (Algorithm 1, BwpManagerController in
    scratch/sdn-bwp/agent.py), one instance per gNB, on the normalised KPIs of this project:

      uRLLC  deadline_failure = max(0, delay/budget - 1) + drop     > 0 -> + step*(1+min(2, f))
             delay/budget < 0.8                                         -> - step/2 (release)
      eMBB   throughput_success = min(1, delivered/offered)       < 1 -> + step*(3 + 2*deficit)
             (not during the first 2.5 s grace period, unless < 0.1)
             success = 1 and prb < 0.6                                  -> - step/5
      mMTC   drop > 0 or prb > 0.8                                     -> + step*(1+drop)
             drop = 0 and prb < 0.3                                     -> - step/2
      clip to [w_min, w_max], normalise, EMA with tau, normalise again.
    Defaults are the minor project's (step 0.05, tau 0.3, w_min 0.10, w_max 0.70). Its PRB
    saturation guard was disabled there (threshold 0) and is omitted. The grace period mirrors
    the original, whose step counter advanced twice per control step (5 s -> 25 steps).
    """
    def __init__(self, step=0.05, tau=0.3, w_min=0.10, w_max=0.70, mmtc_prb_thr=0.80, grace_steps=25):
        self.step, self.tau, self.w_min, self.w_max = step, tau, w_min, w_max
        self.mmtc_prb_thr, self.grace_steps = mmtc_prb_thr, grace_steps
        self.reset()

    def reset(self):
        self.w = np.full((N_GNB, 3), 1 / 3)
        self.t = 0

    def __call__(self, obs):
        k = obs[:, :12].reshape(N_GNB, 3, 4)          # [tput, delay, prb, drop] per slice
        grace = self.t < self.grace_steps
        st = self.step
        new = np.empty_like(self.w)
        for g in range(N_GNB):
            w = self.w[g].copy()
            (tu, du, _, xu), (te, _, pe, _), (_, _, pm, xm) = k[g]
            fail = max(0.0, du - 1.0) + xu
            if fail > 0:
                w[0] += st * (1.0 + min(2.0, fail))
            elif du < 0.8:
                w[0] = max(w[0] - st * 0.5, self.w_min)
            succ = min(1.0, te)
            if succ < 1.0:
                if not grace or succ < 0.1:
                    w[1] += st * (3.0 + (1.0 - succ) * 2)
            elif pe < 0.6:
                w[1] = max(w[1] - st * 0.2, self.w_min)
            if xm > 0 or pm > self.mmtc_prb_thr:
                w[2] += st * (1.0 + xm)
            elif pm < 0.3:
                w[2] = max(w[2] - st * 0.5, self.w_min)
            w = np.clip(w, self.w_min, self.w_max)
            w = np.clip(w, self.w_min, None); w /= w.sum()
            w = (1 - self.tau) * self.w[g] + self.tau * w
            w = np.clip(w, self.w_min, None); new[g] = w / w.sum()
        self.w = new
        self.t += 1
        return _pack(self.w)


heuristic_action = BwpManager()      # module-level instance (warm start); call .reset() per episode


# ---------------------------------------------------------------- Orion-style (Foukas et al. 2017)
ORION_RESERVATION = np.array([0.35, 0.45, 0.20])   # per-slice SLA reservation (uRLLC, eMBB, mMTC)


def orion_action(obs, reservation=ORION_RESERVATION, idle_below=0.5, busy_above=0.9):
    """Orion-like isolation: every slice owns a fixed reservation (its virtual RAN); the slice
    manager is work-conserving, i.e. the idle part of an under-used slice's reservation is
    lent to slices that are using (almost) all of theirs. No learning, no prediction."""
    k = obs[:, :12].reshape(N_GNB, 3, 4)
    prb = np.clip(k[..., 2], 0, 1)                                  # use of own share
    w = np.tile(reservation, (N_GNB, 1)).astype(np.float64)
    idle = np.where(prb < idle_below, w * (1 - prb / idle_below) * 0.5, 0.0)   # lend up to half
    busy = prb > busy_above
    for g in range(N_GNB):
        if busy[g].any() and idle[g].sum() > 0:
            w[g] -= idle[g]
            take = reservation * busy[g]
            w[g] += idle[g].sum() * take / take.sum()
    return _pack(w / w.sum(1, keepdims=True))


def fixed_priority_action(obs):
    return _pack(np.tile([0.5, 0.3, 0.2], (N_GNB, 1)))


CONTROLLERS = {
    "static": static_action,
    "heuristic": heuristic_action,          # minor-project BWP manager (stateful, reset per episode)
    "sla_deficit": sla_deficit_action,
    "orion": orion_action,
    "priority": fixed_priority_action,
    "random": random_action,
}
