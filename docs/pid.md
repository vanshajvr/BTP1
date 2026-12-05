# PID baseline (Phase 3)

Status: **v1 and v2 frozen** (`configs/pid_v1.json`, `configs/pid_v2.json`), both tuned on the same seven tuning
scenarios with the same budget. Code: `controllers/pid.py`, tuning: `controllers/pid_tuning.py`,
`scripts/phase3_tune.py`, report: `scripts/phase3_report.py` (numbers below from `results/phase3_pid.md`).

**Disclosure for the paper (decision D7):** v2 was designed after v1 failed the stuck-valve test scenario.
To limit the leakage, (1) both versions were re-tuned with identical budgets on a tuning set that gained its own
stuck-valve case (different rack and time from the test case), and (2) v2 was then checked on a held-out
stuck-valve scenario created and locked before any controller ran on it (`docs/heldout_log.md`).

## Loop structure

| Loop | Actuator | Measurement | Setpoint | Basis |
| --- | --- | --- | --- | --- |
| 1 (x4) | Rack valve i | GPU lump temperature of rack i | `T_gpu_sp` | Design choice of this study |
| 2 | Pump speed | Header differential pressure | `dp_sp` from loop 3 | CDU pump in differential-pressure PID mode (CDU patents, e.g. US 12,225,688; US 10,928,867) |
| 3 | `dp_sp` | Rack demand (below) | `valve_target` | dp reset from valve position (Hartman; ASHRAE Guideline 36 trim-and-respond) |
| 4 | Primary valve | CDU secondary supply temperature | `T_sup_sp` | Facility valve on secondary supply temperature (US 10,928,867) |

Rack demand seen by loop 3:
- **v1:** the most-open rack valve position.
- **v2:** max over racks of `u_i + req_gain * max(0, T_i - T_gpu_sp - req_band)`. A rack running hot asks for more
  pressure even when its valve cannot move. Guideline 36 request logic also counts temperature requests.

All loops PI (no derivative: 0.1 K sensor noise, lag-dominated direct paths). Back-calculation anti-windup on the
measured actuator position; bumpless start; optional gain scheduling on valve position.

Caveat: the patents show these control modes exist, not that every vendor combines them this way. Check one CDU
vendor manual before calling it "the standard CDU scheme".

## Tuning procedure (identical for v1 and v2)

1. Bump tests on the design plant (PG25, flow-dependent pipes), FOPDT fits: rack valve -> GPU temperature
   k = -15.7 K per unit, tau = 22.4 s; primary valve -> supply temperature
   k = -37.2 K per unit, tau = 44.9 s; pump -> dp k = 172 kPa per unit (static).
   The direct paths carry no transport delay (theta ~ 0); the loop delay acts only through recirculation.
2. SIMC (Skogestad 2003) with theta_eff = theta + one sample and the smooth setting tau_c = max(theta_eff, tau/2).
3. 64 closed-loop evaluations on the seven tuning scenarios (1 SIMC, 48 Latin hypercube, 15 local), seed 2026,
   shared cost `analysis/cost.py`. v2 searches two extra settings (req_gain, req_band).

| | v1 | v2 |
| --- | --- | --- |
| Tuning-set cost (7 scenarios) | 6.98 | 2.30 |
| Plain SIMC candidate cost | 58.45 | 11.11 |
| T_gpu_sp | 72.0 C (at the 72 C bound of the search) | 76.5 C |
| T_sup_sp | 39.6 C | 33.8 C |
| valve_target | 0.91 | 0.93 |
| Gain scheduling | off | off |
| req_gain, req_band | n/a | 0.213 per K, 2.2 K |

v1 cannot cope with a stuck valve, so the search pushed its setpoint to the coldest allowed value (72 C) to buy
margin; it still overshoots the stuck-valve tuning case (388 K s). Static valve gains vary 63x (primary) and 18x
(rack) over the stroke, yet the search turned scheduling off in both versions: within this budget it did not pay.

## Results (3 noise seeds; full table in `results/phase3_pid.md`)

| Scenario | v1 peak / K s over | v2 peak / K s over | Lean open loop peak |
| --- | --- | --- | --- |
| Test, 6 non-fault-like cases | 73-76 C, none | 77-83 C, none | up to 107 C |
| Test spike | 88.1 C / 522 | 82.8 C / 0 | 107.2 C |
| Test stuck valve | 89.5 C / 1452 | 85.4 C / 1.8 | 104.9 C |
| OOD hot fast bursts | 88.6 C / 131 | 85.5 C / 3.2 | 94.3 C |
| Held-out stuck valve during bursts | 84.1 C / 0 | 83.2 C / 0 | 81.4 C |

- Shared cost summed over the 8 test scenarios: v2 3.30, v1 23.67, nominal open loop 6.35, max cooling 25.64.
- Median pumping: v2 0.23 kWh per 30 min, 71 % below the nominal commands (0.80).
- v2 moves its actuators more (e.g. 120 vs 73 units of travel on the bursts): a valve-wear trade-off.
- In the OOD case v2 avoids the limit by pumping much harder (1.65 kWh against 0.37 for v1).

## What the held-out check shows, and what it does not

v2 passed the held-out scenario, but so did v1 and even the lean open loop: the stuck rack received no extra load,
so this scenario was not demanding. It shows v2 does not break on a new fault; it does not show that v2 beats v1
there. The discriminating evidence is the test stuck-valve case, which v2's design had seen. A further held-out
scenario could be created and locked now, but its design would be informed by this result and must be declared
as such (team decision).

## Side finding

Re-tuning v1 with a scenario it structurally cannot handle degraded it elsewhere: the search traded spike
performance for stuck-valve margin (test spike 522 K s over the limit, where the earlier v1 had none).
