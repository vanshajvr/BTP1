"""The ONE cost shared by all three strands (decision D6, provisional weights).

    PID: the tuning objective is `episode_cost` summed over the tuning scenarios.
    MPC: the stage cost in its optimisation is `stage_cost` (or its quadratic approximation).
    RL:  the reward is -stage_cost (plus an action-smoothness term reported separately).

Objective: minimise pumping energy (CDU pump + facility pump proxy) subject to GPU lump temperature
<= T_gpu_max, with violations priced high and actuator travel priced low. The chiller proxy is left out:
with T_fw a disturbance it equals IT heat / COP at steady state, whatever the controller does.
Changing a weight here changes every strand's results: agree it with all co-authors first.
"""
from __future__ import annotations

import numpy as np

WEIGHTS = dict(
    energy=1.0,      # per kWh of pumping energy
    overshoot=0.01,  # per K s above the limit, per rack (100 K s ~ one 30-min episode of nominal pumping)
    travel=0.002,    # per unit of actuator travel (full stroke = 1), summed over actuators
)


def stage_cost(P_pump, P_fw_pump, T_gpu, dpos, dt, T_limit=85.0, w=WEIGHTS) -> float:
    """Cost of one step: powers in kW over the step, T_gpu per rack (C) at its end, dpos = |change in positions|."""
    energy = (P_pump + P_fw_pump) * dt / 3600.0
    over = np.clip(np.asarray(T_gpu) - T_limit, 0, None).sum() * dt
    return float(w["energy"] * energy + w["overshoot"] * over + w["travel"] * np.abs(dpos).sum())


def episode_cost(m: dict, w=WEIGHTS) -> float:
    """Same cost from a metrics dict (analysis.metrics.compute)."""
    travel = m["travel_pump"] + m["travel_primary"] + m["travel_racks"]
    return float(w["energy"] * (m["E_pump_kWh"] + m["E_fw_pump_kWh"]) + w["overshoot"] * m["Ks_above"]
                 + w["travel"] * travel)
