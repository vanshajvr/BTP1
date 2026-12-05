# PID baseline (Phase 3)

Status: **frozen v1** (`configs/pid.json`, tuned on the tuning set only). Code: `controllers/pid.py`,
tuning: `controllers/pid_tuning.py`, `scripts/phase3_tune.py`. Report: `scripts/phase3_report.py`.

## Loop structure

| Loop | Actuator | Measurement | Setpoint | Basis |
| --- | --- | --- | --- | --- |
| 1 (x4) | Rack valve i | GPU lump temperature of rack i | `T_gpu_sp` | Design choice of this study (per-rack temperature valves) |
| 2 | Pump speed | Header differential pressure | `dp_sp` from loop 3 | CDU pump in differential-pressure PID mode (CDU patents, e.g. US 12,225,688; US 10,928,867) |
| 3 | `dp_sp` | Most-open rack valve | `valve_target` | Differential-pressure reset from valve position (Hartman; ASHRAE Guideline 36 trim-and-respond) |
| 4 | Primary valve | CDU secondary supply temperature | `T_sup_sp` | Facility valve modulated on secondary supply temperature (US 10,928,867) |

All loops are PI. Derivative action is omitted: sensors are noisy (0.1 K) and the direct paths are lag-dominated.
Anti-windup is back-calculation tracking the **measured** actuator position (covers saturation, rate limits and
stuck actuators). Start-up is bumpless. The rack and primary loops are gain-scheduled on measured valve position
(static-gain table from the design plant, factor clipped to 1/3 to 3); the search chose scheduling on.

Caveat for the paper: the patents show that these control modes exist, not that every vendor uses this exact
combination. Check against at least one CDU vendor manual before calling it "the standard CDU scheme".

## Tuning procedure (fixed budget, tuning set only)

1. **Bump tests** on the design plant at the nominal point, FOPDT fit per loop:

| Loop | Step | Gain k | tau (s) | theta (s) | Fit RMSE |
| --- | --- | --- | --- | --- | --- |
| Rack valve -> GPU temperature | -0.10 | -15.4 K per unit | 21.7 | 0.2 | 0.002 K |
| Primary valve -> supply temperature | -0.10 | -35.0 K per unit | 45.4 | 0.0 | 0.07 K |
| Pump speed -> header dp | +0.05 | 172 kPa per unit | 0.05 | 0.0 | 0 |

   The direct paths carry no transport delay (the 24 s loop delay only acts through recirculation), so the
   fitted theta is ~0.
2. **SIMC** (Skogestad 2003, *J. Process Control* 13:291-309) with effective delay = theta + one sample and the
   smooth setting tau_c = max(theta_eff, tau/2). Tight SIMC (tau_c = theta ~ 0) would chatter on sensor noise.
3. **Search**: 64 closed-loop evaluations on the six tuning scenarios (1 SIMC candidate, 48 Latin-hypercube,
   15 local), seed 2026, minimising the shared cost `analysis/cost.py`. Gains searched as multipliers on SIMC;
   setpoints and the scheduling switch searched directly (space in `configs/pid.json`).

Result: tuning-set cost 1.92 against 2.82 for plain SIMC (32 % lower); no limit violation on any tuning scenario.

Frozen values: T_gpu_sp 77.1 C, T_sup_sp 34.0 C, valve_target 0.80, gain scheduling on; gains in `configs/pid.json`.

**Gain scheduling evidence:** across 30-100 % stroke the static gain varies 63x (primary valve, because the heat
exchanger saturates at high facility flow) and 18x (rack valves). The equal-percentage valve does not linearise
this loop.

## Test-set results (frozen v1, 3 noise seeds; `results/phase3_pid.md`)

- Nominal, spike, ramp, hot water, sensor noise, pump degradation: GPUs held at 77-79 C (spike peak 83.7 C) on
  0.22-0.39 kWh of pumping per 30 min, about 70 % less than the nominal open-loop commands (0.81 kWh). Lean open
  loop pumps similarly but reaches 107 C on the spike.
- Bursts: peak 85.2 C, 0.6 K s over the limit (marginal).
- OOD hot fast bursts: peak 88.1 C, 101 K s over the limit (lean open loop: 12,600 K s).
- **Stuck valve: fails, peak 116 C** (lean open loop 105 C, nominal open loop 78 C).

## Failure analysis: stuck valve

The fault occurs at 300 s, while the PID is still lowering pressure from the common start, so rack 2's valve
freezes at 0.38. Loop 3 sees only valve positions: the three healthy valves sit below the 0.80 target, so it keeps
**cutting** the pressure setpoint (45 to 28 kPa) while rack 2 starves; the spike then takes it to 116 C. A stuck valve
sends no "request", so a reset driven only by valve position cannot hear it.

Known fix inside the same cited scheme: Guideline 36 request logic also raises requests from **temperature
error** (a zone well above its setpoint), not only from loop output. A v2 reset would take
`demand_i = max(u_i, u_i + kappa * max(0, T_i - T_gpu_sp - band))`.

**Not applied**, because this failure was found on the test set. Options for the team:
1. Keep v1 as the reported PID and present the failure as a finding (a real weakness of position-only reset).
2. Add v2, state in the paper that it was designed after seeing the v1 test result, report both, and validate v2
   on a new held-out fault scenario that no controller has been run on (a different rack, time and fault).
