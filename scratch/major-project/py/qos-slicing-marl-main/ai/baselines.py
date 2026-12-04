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


def heuristic_action(obs):
    """Stand-in for the minor-project BWP manager: more weight to slices missing their SLA.
    TODO: replace the body with the real BwpManagerController rule from the minor project
    (same inputs: per-slice KPIs) so the warm start and the baseline are the real heuristic."""
    k = obs[:, :12].reshape(N_GNB, 3, 4)
    deficit = np.maximum(0, 1 - k[..., 0]) + np.maximum(0, k[..., 1] - 1) + 0.2
    return _pack(deficit / deficit.sum(1, keepdims=True))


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
    "heuristic": heuristic_action,
    "orion": orion_action,
    "priority": fixed_priority_action,
    "random": random_action,
}
