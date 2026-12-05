"""Plant-parameter uncertainty (decision D8: robust tuning for all controllers).

Most plant-specific parameters are ASSUMED, so every controller is designed for a plant that may differ from
its nominal model. Two uses, both inside +-PERTURB of the nominal values:

- TUNING_PLANTS: a fixed, seeded set of perturbed plants. Tuning objectives (PID, MPC) average the shared cost
  over the nominal plant and these plants, on the tuning scenarios.
- sample_plant(rng): a fresh random plant per RL training episode (same ranges, Phase 5).

Phase 6 sensitivity uses one-at-a-time +-20 % changes and a different seed, so reported robustness is not
measured on the plants used for tuning. Cited values (cp, rho, rangeability, flow exponent), structure
(n_cells), reference points, sensor noise and actuator limits are not perturbed.
"""
from __future__ import annotations

import numpy as np

from plant.params import values

PERTURB = 0.20
UNCERTAIN = ("H0", "a", "kc", "kr", "kvf", "eta_pump", "Cj", "Cc", "R0", "UA0", "tau_hx", "mp_max",
             "M_sup", "M_ret")
TUNING_SEED = 7
N_TUNING_PLANTS = 2


def sample_plant(rng: np.random.Generator) -> dict:
    """Overrides for one random plant: each uncertain parameter scaled by U(1 - PERTURB, 1 + PERTURB)."""
    p = values()
    return {k: float(p[k] * rng.uniform(1 - PERTURB, 1 + PERTURB)) for k in UNCERTAIN}


def tuning_plants() -> list[dict | None]:
    """Nominal plant (None) followed by the fixed seeded perturbed plants used by every tuning objective."""
    rng = np.random.default_rng(TUNING_SEED)
    return [None] + [sample_plant(rng) for _ in range(N_TUNING_PLANTS)]


def same_plants(a, b, rtol: float = 1e-12) -> bool:
    """Plant lists equal up to floating-point round-off. Derived nominal parameters can differ in the last
    bit between platforms (libm), so a frozen config written on one machine must still match on another."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if (x is None) != (y is None):
            return False
        if x is not None and (set(x) != set(y) or not all(np.isclose(x[k], y[k], rtol=rtol, atol=0) for k in x)):
            return False
    return True
