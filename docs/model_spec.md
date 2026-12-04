# Plant model spec (Phase 0 one-pager)

Single-phase direct-to-chip loop: 4 racks on one CDU. dt = 1 s. Parameters and their sources: `docs/parameters.md` (generated from `plant/params.py`).

## Signals
- Commands (6): pump speed w, primary valve v, rack valves u1..u4. All 0..1, range- and rate-limited.
- Disturbances (5): rack heat Q1..Q4 (kW), facility water supply temperature T_fw (C).
- Sensors: GPU lump temperature per rack, rack inlet/outlet, CDU supply/return, rack flows, total flow, header dp, actuator positions, rack heat, T_fw. Controllers may use only these (`Plant.measure()`).
- State (35 at dt = 1 s): Tj(4), Tc(4), T_sup, supply pipe buffer (13), return pipe buffer (13).

## Equations
1. Pump: H = H0 w^2 - a m^2. Branch: K_i = kr + kvf / u_i^2. Parallel branches share header dp: m_i = sqrt(dp / K_i), Keq = 1/(sum K_i^-1/2)^2, m = w sqrt(H0 / (a + kc + Keq)).
2. Pump power: P = (m / rho) H / eta. Facility pump proxy: P_fwp_max (m_p / m_p,max)^3.
3. Primary valve (equal percentage): m_p = m_p,max * R^(v - 1).
4. Rack lumps: Cj dTj/dt = Q - (Tj - Tc)/R(m_i); Cc dTc/dt = (Tj - Tc)/R(m_i) - m_i cp (Tc - T_in); R(m) = R0 (mref/m)^0.8.
5. Return mixing: T_ret = sum(m_i Tc_i) / sum(m_i).
6. CDU HX, counterflow epsilon-NTU: 1/UA = (1/UA0)[0.5 (m_s/m_s,ref)^-0.8 + 0.5 (m_p/m_p,ref)^-0.8]; NTU = UA / C_min; outlet target T_s,out = T_ret,CDU - eps C_min (T_ret,CDU - T_fw) / C_s; first-order lag tau_hx (exact discretisation).
7. Pipes: pure delays theta_sup, theta_ret (12 s each, flow-independent). Each pipe has round(theta/dt)+1 cells and its outlet is the mean of the two oldest, which centres the delay on theta.
8. Chiller proxy: q_hx / COP, COP = cop_a + cop_b (T_fw - 30).

Integration: hydraulics algebraic; rack lumps explicit Euler with 2 sub-steps; inputs held over [t, t + dt).

## Verified (tests/test_plant.py, 19 checks)
Flow split sums to total; equal header dp per branch; pump curve balance; equal valves give equal flows; opening one valve steals flow from the others; flow and power rise with speed; equal-% valve; R falls with flow; 0 <= eps <= 1 and second law; UA = UA0 at reference; steady-state energy balance (IT heat = HX heat to 1e-6); zero drift at equilibrium; rate and range limits; exact 24 s loop delay; dt = 1 s within 0.15 K of a dt = 0.125 s reference over a 90 C transient; rack time constant 8-40 s (measured 21 s); 60 s linear prediction within 5 % (measured 3 %); no hidden state in measurements.

## Simplifications to state in the paper
- Lumped per rack, not per GPU; one temperature represents all GPUs in a rack.
- Constant transport delays (a real delay is volume / flow and grows at low flow).
- Water as coolant; no fluid property variation with temperature.
- Inherent valve characteristic, no valve authority; constant pump efficiency.
- No heat loss from pipes; no dew-point or condensation model yet.

## Open decisions
- D1 (resolved 2026-12-04): all three strands in Python, one shared plant.
- D2 (provisional 2026-12-04): 1800 s episodes at dt = 1 s for every scenario and controller. Still open: RL action repeat; MPC at 1 s or 5 s with hold.
- D3: facility water temperature. A disturbance (current) or a 7th command (a supply set point)? With T_fw as a disturbance, controllers only trade pump energy against temperature, so energy differences will be small. Making it a command adds the larger chiller trade-off but also extends the scope beyond the CDU.
- D4: coolant (water vs PG25) and a datasheet GPU limit in place of the assumed 85 C.
- D5: flow-dependent transport delay (more realistic, harder for MPC).
- D6: the operating objective. With the nominal commands no test scenario exceeds 85 C (worst peak 79.5 C), so "stay safe" alone is trivial. Proposed: minimise pump plus facility-pump energy subject to GPU lump temperature <= 85 C, which pushes every controller to run near the limit. The lean open-loop reference (constant pump speed 0.395, 80 C at nominal load) shows the tension: pump energy falls 6x but spikes reach 107 C. All three strands must use the same objective and weights.
