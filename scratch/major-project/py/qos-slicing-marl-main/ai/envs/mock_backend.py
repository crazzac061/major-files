import numpy as np
from ai.spec import N_GNB, R
from ai.envs.shares import normalise, shares
from ai.envs.traffic_scenarios import TrafficScenario

BASE_LOAD = np.array([0.35, 0.45, 0.15])   # uRLLC, eMBB, mMTC demand vs capacity 1.6
ATTACK_T_S = 25.0                           # adversarial mMTC start (same as --attackTime=25)


class MockBackend:
    """Stands in for ns-3. Same interface as Ns3Backend: reset(seed), step(action01).

    `budget` is the shared DL symbol budget in BWP-equivalents, identical to --shareBudget in
    slicing-sim.cc. Per-slice capacity = 1.6 * share_s, so more share for one slice means less
    for the others (zero-sum) whenever budget < 3. With budget = 1 this equals the old
    cap = 1.6 * w behaviour.
    """
    def __init__(self, adversarial=False, cyclic=False, budget=1.0, traffic="default", strength=1.0):
        self.adversarial, self.cyclic, self.budget, self.traffic = adversarial, cyclic, budget, traffic
        self.strength = strength          # randomisation strength of the 'random' profile (curriculum)
        self.scn = None
        self.rng = np.random.default_rng(0); self.t = 0

    def reset(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.opt_beam = self.rng.integers(4, 12, size=(N_GNB, R))
        self.skew = self.rng.uniform(0.8, 1.2, size=(N_GNB, 3))
        # traffic profile (ai/envs/traffic_scenarios.py); its own RNG stream, so the default
        # profile reproduces the earlier results exactly
        self.scn = None if self.traffic == "default" else TrafficScenario(self.traffic, seed, N_GNB, self.cyclic,
                                                                            self.strength)
        a = np.zeros((N_GNB, 3 + 1 + R)); a[:, :3] = 1 / 3; a[:, 3] = 1.0; a[:, 4:] = 0.5
        return self._simulate(a, 0.0), {"t_s": 0.0}

    def step(self, action01):
        a = np.nan_to_num(np.clip(action01, 0, 1))
        self.t += 1
        raw = self._simulate(a, self.t * 0.1)
        t_s = self.t * 0.1
        attack = float(self.adversarial and (t_s % 50 if self.cyclic else t_s) >= ATTACK_T_S)
        return raw, {"t_s": t_s, "power": raw["p_energy"].copy(), "attack": attack}

    def _phase(self, t_s):
        if self.scn is not None:
            m = self.scn(t_s).copy()
            if self.cyclic: t_s = t_s % 50
            if self.adversarial and t_s >= ATTACK_T_S: m[:, 2] *= 50.0
            return m
        if self.cyclic: t_s = t_s % 50
        m = np.ones((N_GNB, 3))
        if 15 <= t_s < 30:   m[:, 0] = 2.0; m[:, 1] = 0.4      # uRLLC burst, eMBB reduced
        elif 30 <= t_s < 45: m[:, 1] = 2.0                      # eMBB surge
        elif t_s >= 45:      m[:, 2] = 10.0                     # mMTC flood
        if self.adversarial and t_s >= ATTACK_T_S: m[:, 2] *= 50.0   # misbehaving mMTC
        return m

    def _simulate(self, a, t_s):
        w = normalise(a[:, :3])                       # same order as C++: normalise, floor, renormalise
        sh = shares(w, self.budget)                   # shared-budget water-filling
        p = a[:, 3]
        beams = np.minimum((a[:, 4:] * 16).astype(int), 15)
        load = BASE_LOAD * self.skew * self._phase(t_s) * self.rng.normal(1, 0.05, (N_GNB, 3))
        ris_gain = 6.0 * np.exp(-((beams - self.opt_beam) / 3.0) ** 2)       # dB-like
        cap = 1.6 * np.maximum(sh, 0.01) * ((0.5 + 0.5 * p) * (1 + 0.03 * ris_gain.sum(1)))[:, None]
        served = np.minimum(load, cap)
        rho = load / cap
        tput = served / load
        delay = np.clip(0.4 + 0.6 * rho ** 2, 0, 5)
        prb = np.clip(rho, 0, 1)
        drop = np.clip(1 - cap / load, 0, 1)
        kpi = np.stack([tput, delay, prb, drop], -1).reshape(N_GNB, 12)
        return {"kpi": kpi.astype(np.float32),
                "ris_gain": ris_gain.astype(np.float32),
                # linear power / max power, same as ns-3: p in [0,1] maps to 30..43 dBm
                "p_energy": (10.0 ** (1.3 * (p - 1.0))).astype(np.float32),
                "ho": (self.rng.random(N_GNB) < 0.01).astype(np.float32)}