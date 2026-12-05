# MPC (Phase 4)

Status: **frozen** (`configs/mpc.json`), robust-tuned (decision D8) with the same budget, seed, tuning set and
cost as the PID. Code: `controllers/mpc.py`, tuning: `controllers/mpc_tuning.py`, `scripts/phase4_tune.py`,
report: `scripts/phase4_report.py` (numbers below from `results/phase4_mpc.md`). Reference implementation for the
MPC strand: the MPC co-author should review and own it.

## Design

| Part | Choice |
| --- | --- |
| Timing (D2) | New decision every 5 s, command held for 5 plant steps |
| Model | Design plant (nominal parameters only), linearised every decision around the current estimate (`plant.model.linearize`); the 24 pipe cells are ordinary states, so the flow-dependent delay is in the model |
| State estimate | Observer: design model driven by measured positions, loads and facility water; measured temperatures pulled toward the sensors (gain `obs_gain`), pipe interiors corrected by interpolation |
| Offset-free action | Per-rack heat bias and facility-water bias integrated from the innovations (`k_heat`, `k_fw`) |
| Prediction | `Np` decisions ahead, 3 free moves, the last held to the end of the horizon; load forecast by persistence (perfect forecast only as an ablation) |
| Cost | Shared cost J: linearised pumping energy + overshoot above (85 C - `margin`) through slack variables, priced at `w_slack` x the shared price + L1 actuator travel + small quadratic move penalty `w_move` |
| Constraints | Actuator ranges and rate limits (hard); temperature limit (soft) |
| Solver | QP in CVXPY: OSQP, with CLARABEL as a retry when OSQP hits its iteration limit; a diverged estimate holds the last command |

## Tuning (same procedure as PID, robust objective D8)

64 closed-loop evaluations (hand defaults + 48 Latin hypercube + 15 local), seed 2026; each candidate scored on
the 7 tuning scenarios on the nominal plant and two seeded perturbed plants (ASSUMED parameters within +-20 %).
Robust objective 1.13 against 1.40 for the hand defaults; zero overshoot and zero QP failures for the frozen
settings on all 21 tuning runs.

Frozen settings: margin 1.3 K, w_slack 14.4, w_move 0.025, obs_gain 0.48, k_heat 0.19, k_fw 0.009, Np 20
(100 s horizon, at the upper bound of the search range).

**Why robust tuning (D8).** The first MPC, tuned on the nominal plant only, settled on a 1.0 K margin and
overshot by 86 to 245 K s when the plant differed from its model (weaker heat exchanger, worse cold plates,
heavier racks, worn pump), while PID v2 stayed safe. Tuning against perturbed plants made it raise its overshoot
price and smooth its moves; it now passes the same mismatch check. PID configurations did not change under the
robust objective.

## Checks (`tests/test_mpc.py`)

- Linear prediction against the nonlinear design model: about 1 % error for small moves, 6-9 % for 0.05 moves
  (the nonlinearity re-linearisation every 5 s handles).
- Zero QP failures; p95 solve time under 0.5 s; commands change only every 5 s.
- The MPC's model stays nominal whatever the true plant is.
- Model mismatch (UA -20 %, R0 +20 %, Cj +20 %, pump head -10 %): no overshoot, settles back near its target.
- Frozen config reproduces its tuning score.

## Results (3 noise seeds)

| | MPC | PID v2 |
| --- | --- | --- |
| Shared cost, 8 test scenarios | 1.34 | 3.30 |
| Median pumping per 30 min (test, OOD, held-out) | 0.15 kWh | 0.23 kWh |
| Typical GPU temperature | about 84 C | about 77 C |
| Test stuck valve | 84.4 C, no overshoot | 85.4 C, 1.8 K s |
| OOD hot fast bursts | 85.3 C, 0.9 K s; 0.34 kWh | 85.5 C, 3.2 K s; 1.65 kWh |
| Held-out stuck valve | 83.8 C, none | 83.2 C, none |
| Actuator travel (test) | 2 to 19 units | 41 to 120 units |
| Solve time | p95 25 ms, max 108 ms; 0 failures, 3 fallbacks | under 0.04 ms |

**Caveat before any energy claim:** the MPC runs the GPUs about 7 K warmer than PID v2. Both follow the same
cost, which rewards running close to the limit, but part of the energy gap is temperature, not control quality.
Phase 6 must compare at matched temperature (plan rule 4).

**Forecast value (test set, seed 0):** a perfect load forecast barely changes the cost (within 0.01 on most cases)
and is worse on the bursts (0.31 against 0.20): the weights were tuned with persistence forecasts, and acting on
known burst edges makes the MPC pre-cool and overshoot the next edge. Not re-tuned.

**Horizon (tuning set, seed 0):** 40 s 1.42, 60 s 1.13, 80 s 1.05, 100 s 1.04. Returns flatten beyond 80 s
(the loop delay plus heat-exchanger lag); the search chose the upper bound, 100 s, with little gain over 80 s.

## Open
- The MPC co-author should review the observer and QP and decide whether to keep this design.
- Dew-point floor on supply temperature: not modelled in the plant yet, so not in the MPC.
