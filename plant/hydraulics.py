"""Algebraic hydraulics: pump curve, parallel rack branches, primary valve.

Pressure in kPa, mass flow in kg/s, power in kW. Hydraulics settle in well under
a second, so they are treated as algebraic (no states).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Hydraulics:
    m: float              # total secondary flow (kg/s)
    mi: np.ndarray        # flow per rack (kg/s)
    dp_hdr: float         # supply-to-return header differential (kPa)
    dp_pump: float        # pump head (kPa)
    p_pump: float         # pump electrical power (kW)


def branch_K(u: np.ndarray, p: dict) -> np.ndarray:
    """Resistance of each rack branch: fixed part + valve part kvf/u^2 (dp = K m^2)."""
    return p["kr"] + p["kvf"] / np.square(u)


def secondary(w: float, u: np.ndarray, p: dict) -> Hydraulics:
    """Closed-form operating point of the pump against parallel branches.

    Parallel branches share the header dp, so m_i = sqrt(dp/K_i) and the
    equivalent resistance is Keq = 1 / (sum 1/sqrt(K_i))^2. The pump curve
    H0 w^2 - a m^2 must equal (kc + Keq) m^2.
    """
    u = np.asarray(u, dtype=float)
    K = branch_K(u, p)
    keq = 1.0 / np.sum(1.0 / np.sqrt(K)) ** 2
    m = w * np.sqrt(p["H0"] / (p["a"] + p["kc"] + keq))
    dp_hdr = keq * m * m
    mi = np.sqrt(dp_hdr / K)
    dp_pump = p["H0"] * w * w - p["a"] * m * m
    p_pump = (m / p["rho"]) * dp_pump / p["eta_pump"]   # m^3/s * kPa = kW
    return Hydraulics(m=m, mi=mi, dp_hdr=dp_hdr, dp_pump=dp_pump, p_pump=p_pump)


def primary_flow(v: float, p: dict) -> float:
    """Equal-percentage valve: flow changes by the same fraction per unit stroke."""
    return p["mp_max"] * p["rangeability"] ** (v - 1.0)


def facility_pump_power(mp: float, p: dict) -> float:
    """Facility-side pumping attributed to this CDU, affinity law P ~ m^3. ASSUMED proxy."""
    return p["P_fwp_max"] * (mp / p["mp_max"]) ** 3
