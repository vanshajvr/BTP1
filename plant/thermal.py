"""Thermal parts: rack lumps, flow-dependent resistance, CDU heat exchanger.

Temperatures in C, heat in kW, capacities in kJ/K.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def resistance(mi: np.ndarray, p: dict) -> np.ndarray:
    """GPU-to-coolant resistance R = R0 (mref/m)^r_exp. Falls as flow rises."""
    return p["R0"] * (p["mref"] / np.asarray(mi)) ** p["r_exp"]


def rack_derivatives(Tj, Tc, Tin, Q, mi, p):
    """Two lumps per rack.

    Cj dTj/dt = Q - (Tj - Tc)/R
    Cc dTc/dt = (Tj - Tc)/R - m cp (Tc - Tin)    (coolant lump = rack outlet temperature)
    """
    q = (Tj - Tc) / resistance(mi, p)
    dTj = (Q - q) / p["Cj"]
    dTc = (q - mi * p["cp"] * (Tc - Tin)) / p["Cc"]
    return dTj, dTc


def mixed_return(Tc: np.ndarray, mi: np.ndarray) -> float:
    """Flow-weighted mixing of rack outlet streams in the return header."""
    return float(np.dot(Tc, mi) / np.sum(mi))


@dataclass(frozen=True)
class HXResult:
    eps: float      # effectiveness, 0..1
    q: float        # heat moved to facility water (kW)
    T_out_s: float  # steady secondary outlet temperature (C), before the HX lag
    T_out_p: float  # facility water return temperature (C)
    ua: float       # conductance (kW/K)


def heat_exchanger(ms: float, mp: float, T_in_s: float, T_fw: float, p: dict) -> HXResult:
    """Counterflow plate HX by epsilon-NTU.

    Film resistances on the two sides add in series, each scaling with flow^-0.8,
    so 1/UA = (1/UA0) [0.5 (ms/ms_ref)^-0.8 + 0.5 (mp/mp_ref)^-0.8]. UA = UA0 at
    the reference flows. Wall resistance is folded into the two halves (ASSUMED split).
    """
    e = p["r_exp"]
    ua = p["UA0"] / (0.5 * (ms / p["ms_ref"]) ** -e + 0.5 * (mp / p["mp_ref"]) ** -e)
    cs, cpf = ms * p["cp"], mp * p["cp"]
    cmin, cmax = min(cs, cpf), max(cs, cpf)
    cr = cmin / cmax
    ntu = ua / cmin
    if abs(1.0 - cr) < 1e-9:
        eps = ntu / (1.0 + ntu)
    else:
        x = np.exp(-ntu * (1.0 - cr))
        eps = (1.0 - x) / (1.0 - cr * x)
    q = eps * cmin * (T_in_s - T_fw)
    return HXResult(eps=float(eps), q=float(q), T_out_s=T_in_s - q / cs,
                    T_out_p=T_fw + q / cpf, ua=float(ua))


def chiller_power(q: float, T_fw: float, p: dict) -> float:
    """Chiller / heat-rejection proxy: q / COP, COP rising with facility supply temperature.

    ASSUMED linear COP. With T_fw a disturbance, controllers only move this through q
    (which equals the IT load at steady state). See docs/model_spec.md, open decision D3.
    """
    cop = max(1.0, p["cop_a"] + p["cop_b"] * (T_fw - 30.0))
    return max(q, 0.0) / cop
