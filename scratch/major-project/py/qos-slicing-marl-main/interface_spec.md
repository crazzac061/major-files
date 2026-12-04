# Interface Spec v1.0.0

Per-gNB KPIs are normalised: throughput/target, delay/budget,
PRB util in [0,1], drop in [0,1].

- Near-RT step: 100 ms, episode 50 s = 500 steps, Non-RT every 100 steps
- Observation per gNB: 25 floats = kpi(12) + khat(6) + w_A1(3) + g_RIS(R=2) + p_energy(1) + ho(1)
- Action per gNB: 6 floats in [0,1] = w_BWP(3) + p_tx(1) + b_RIS(2)
- Agents: 3 (gNB 0, 1, 2), fixed order
## KPI vector k (12 floats per gNB), exact definitions

Produced by `GnbStepKpi::ToVector()` in `sim/slice-kpi-collector.h` and by `MockBackend`.
Layout: slice s in (uRLLC, eMBB, mMTC) -> `[tput, delay, prb, drop]` at index `s*4 + m`.

| m | name  | definition (one 100 ms window, UEs served by this gNB)                  | range   |
|---|-------|--------------------------------------------------------------------------|---------|
| 0 | tput  | bytes delivered / bytes offered (1.0 when nothing was offered)           | [0, 2]  |
| 1 | delay | p99 one-way delay / budget; 5.0 if traffic was offered but none arrived  | [0, 5]  |
| 2 | prb   | data RB x symbols used / RB x symbols the slice is allowed (its share)   | [0, 1]  |
| 3 | drop  | 1 - rx/tx of the packets sent one window earlier (lost or > ~1 window late) | [0, 1] |

Delay budgets (ns-3 `--slaUrllcMs/--slaEmbbMs/--slaMmtcMs`): uRLLC 1 ms (proposal 6.1),
eMBB 300 ms (5QI 9 PDB), mMTC 60 ms. Raw values (Mbps, ms) stay in the `*-step-kpi.csv` files.

## Other observation entries

| entry    | definition                                                                     |
|----------|--------------------------------------------------------------------------------|
| khat     | LSTM forecast (2 steps ahead) of the 6 tput/delay entries; = current k until trained |
| w_A1     | Non-RT intent weights (uRLLC, eMBB, mMTC), same for every gNB, sum 1            |
| g_RIS    | RIS gain per panel; 0 in ns-3 until a RIS model is installed (`SetRisGainFn`)   |
| p_energy | LINEAR tx power relative to max: 10^((P_dBm - 43)/10), P_dBm = 30 + 13 p_tx; 1.0 at full power |
| ho       | 1 if a handover (or, in detect-only mode, an A3 candidate) happened in the window |

## ns-3 bridge (ns3-gym, `sim/slice-gym-env.h` <-> `ai/envs/ns3_backend.py`)

- ns-3 sends Box float `[3, 16]` per state = `k(12) | g_RIS(2) | p_energy | ho`; khat and w_A1
  are added in Python (`SliceEnv`), giving the 25-float observation above.
- Python sends Box float `[3, 6]` = the action above. It is applied at once and holds for the
  next 100 ms window. Weights are sanitised, floored (0.05) and normalised in C++
  (`SliceControl::Normalise`, mirrored by `ai/envs/shares.py`); shares = water-filling of the
  budget `--shareBudget` (default 1.5 BWP-equivalents) capped at 1 per slice.
- RIS beam index = min(15, floor(16 b)).
- One episode = one program run: reset state (window 0 under equal weights) + 500 steps, then
  game over. Extra info string: `step=..;t=..;phase=..;attack=0|1`.
- The reward is computed in Python (`ai/reward.py`); ns-3 sends 0.
