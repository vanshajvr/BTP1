# Plant model spec (Phase 0 one-pager)

Single-phase direct-to-chip loop: 4 racks on one CDU. dt = 1 s. Parameters and their sources: `docs/parameters.md` (generated from `plant/params.py`).

## Signals
- Commands (6): pump speed w, primary valve v, rack valves u1..u4. All 0..1, range- and rate-limited.
- Disturbances (5): rack heat Q1..Q4 (kW), facility water supply temperature T_fw (C).
- Sensors: GPU lump temperature per rack, rack inlet/outlet, CDU supply/return, rack flows, total flow, header dp, actuator positions, rack heat, T_fw. Controllers may use only these (`Plant.measure()`).
- State (33): Tj(4), Tc(4), T_sup, supply pipe cells (12), return pipe cells (12).

## Equations
1. Pump: H = H0 w^2 - a m^2. Branch: K_i = kr + kvf / u_i^2. Parallel branches share header dp: m_i = sqrt(dp / K_i), Keq = 1/(sum K_i^-1/2)^2, m = w sqrt(H0 / (a + kc + Keq)).
2. Pump power: P = (m / rho) H / eta. Facility pump proxy: P_fwp_max (m_p / m_p,max)^3.
3. Primary valve (equal percentage): m_p = m_p,max * R^(v - 1).
4. Rack lumps: Cj dTj/dt = Q - (Tj - Tc)/R(m_i); Cc dTc/dt = (Tj - Tc)/R(m_i) - m_i cp (Tc - T_in); R(m) = R0 (mref/m)^0.8.
5. Return mixing: T_ret = sum(m_i Tc_i) / sum(m_i).
6. CDU HX, counterflow epsilon-NTU: 1/UA = (1/UA0)[0.5 (m_s/m_s,ref)^-0.8 + 0.5 (m_p/m_p,ref)^-0.8]; NTU = UA / C_min; outlet target T_s,out = T_ret,CDU - eps C_min (T_ret,CDU - T_fw) / C_s; first-order lag tau_hx (exact discretisation).
7. Pipes (decision D5): tanks in series, n = 12 well-mixed cells per pipe, (M/n) dT_j/dt = m (T_{j-1} - T_j). Mean transit time = M / m: 12 s each way at 9.6 kg/s, about 19 s at 6 kg/s. Implicit (backward Euler) update, stable at any flow.
8. Chiller proxy: q_hx / COP, COP = cop_a + cop_b (T_fw - 30).

Integration: hydraulics algebraic; rack lumps explicit Euler, pipes implicit, HX lag exact, 2 sub-steps; inputs held over [t, t + dt).
Coolant (decision D4): PG25, cp 3.95 kJ/(kg K), rho 1020 kg/m3 (sources in docs/parameters.md).

## Verified (tests/test_plant.py, 23 checks)
Flow split sums to total; equal header dp per branch; pump curve balance; equal valves give equal flows; opening one valve steals flow from the others; flow and power rise with speed; equal-% valve; R falls with flow; 0 <= eps <= 1 and second law; UA = UA0 at reference; steady-state energy balance (IT heat = HX heat to 1e-6); zero drift at equilibrium; rate and range limits; mean pipe transit = mass / flow at three flows; loop delay grows when the pump slows; almost nothing arrives in the first half of the transit time; dt = 1 s within 0.15 K of a dt = 0.125 s reference over a 90 C transient; rack time constant 8-40 s (measured 21 s); 60 s linear prediction within 5 % (measured 3 %); no hidden state in measurements.

## Simplifications to state in the paper
- Lumped per rack, not per GPU; one temperature represents all GPUs in a rack.
- Pipes as tanks in series (captures flow-dependent delay and some front spreading; not a detailed pipe-flow model).
- PG25 properties fixed at ~35 C; viscosity effects folded into the ASSUMED resistances.
- Inherent valve characteristic, no valve authority; constant pump efficiency.
- No heat loss from pipes; no dew-point or condensation model yet.

## Decisions (agreed 2026-12-05 unless noted; changing any of them means re-running the tuning scripts)
- D1: all three strands in Python, one shared plant (2026-12-04).
- D2: plant and harness at dt = 1 s, 1800 s episodes. PID acts every 1 s. MPC acts every 5 s and holds each command for 5 plant steps. RL uses action repeat 5 (one decision per 5 s). MPC and RL therefore decide at the same rate.
- D3: facility water temperature stays a disturbance. Energy results are about pumping; safety and transients are the headline.
- D4: coolant PG25 with cited properties. Rule for all parameters: cite a real value where one exists; label ASSUMED only plant-specific values nobody publishes, and cover those with +-20 % sensitivity runs in Phase 6.
- D5: flow-dependent pipe delay (tanks in series), because the shared objective pushes every controller toward low flow, where a fixed delay would flatter lean operation.
- D6: shared cost `analysis/cost.py` (pumping kWh + 0.01 per K s above the limit + 0.002 per unit travel), GPU limit 85 C. Provisional until co-authors and guide confirm.
- D7: PID v1 kept and reported. PID v2 (temperature-based requests in the dp reset) added; the paper states that v2 was designed after seeing v1 fail the stuck-valve test. Both are tuned with the same budget on the same tuning set, which gains a stuck-valve case (different rack and time from the test case). v2 is validated on a new held-out stuck-valve scenario created and locked before any controller ran on it.

- D8 (2026-12-05): robust tuning for all controllers. Tuning objectives average the shared cost over the nominal plant and two seeded perturbed plants (each ASSUMED plant parameter scaled within +-20 %, `sim/uncertainty.py`); PID v1, v2 and MPC are tuned this way with the same budget, and RL trains on randomly perturbed plants from the same ranges. Triggered by a tuning-side check: the nominally tuned MPC kept a 1 K margin and overshot under model mismatch, while PID v2 did not. Phase 6 sensitivity uses one-at-a-time +-20 % and a different seed.

- Phase 5 RL design notes (2026-12-05, inside the RL strand, no shared decision changed): RL training scenarios gain a stuck-valve family (random rack, time and load pattern) because PID and MPC were tuned on a stuck-valve case; the RL reward is the shared stage cost, capped below per decision so early random exploration does not swamp the critic (selection always uses the uncapped cost). Details and pilots: `docs/rl.md`.

## Still open
- Ownership of the shared plant and harness among the co-authors; guide review of the spec (Phase 0 gate).
