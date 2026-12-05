"""Plant parameters for the 4-rack direct-to-chip (D2C) cooling loop.

Rule: no number used by the plant lives anywhere else. Every entry carries a
`source`. "ASSUMED" means the value was picked to give plausible magnitudes and
must be replaced or justified before results go into the paper.

Run `python -m plant.params` to print the table as markdown (docs/parameters.md).
"""
from __future__ import annotations

from dataclasses import dataclass

N_RACKS = 4
A = "ASSUMED"


@dataclass(frozen=True)
class Param:
    value: float
    unit: str
    source: str
    note: str = ""


PARAMS: dict[str, Param] = {
    # ---- fluid -----------------------------------------------------------
    "cp": Param(3.95, "kJ/(kg K)", "PG25 (25 % v/v propylene glycol), ASHRAE Handbook - Fundamentals glycol tables, read at ~35 C",
                "Decision D4. PG25 as defined in the OCP liquid-cooling guidelines. ~7 % below water. Viscosity effects are "
                "absorbed in the ASSUMED resistances (kr, kvf, R0), not modelled separately."),
    "rho": Param(1020.0, "kg/m^3", "PG25 at ~35 C (Antifrogen PG 25 datasheet: 1024 kg/m^3 at 20 C)"),
    # ---- secondary hydraulics (pump curve, branches) ----------------------
    "H0": Param(270.0, "kPa", A, "Pump shut-off head at full speed. Head = H0 w^2 - a m^2 (affinity law form)."),
    "a": Param(0.5, "kPa/(kg/s)^2", A, "Pump curve droop."),
    "kc": Param(0.30, "kPa/(kg/s)^2", A, "Common-path resistance (CDU HX secondary side, headers)."),
    "kr": Param(6.0, "kPa/(kg/s)^2", A, "Fixed resistance of one rack branch (cold plates, hoses)."),
    "kvf": Param(2.0, "kPa/(kg/s)^2", A, "Rack valve resistance at full open; K_valve = kvf / u^2."),
    "eta_pump": Param(0.6, "-", A, "Wire-to-water pump efficiency, constant."),
    # ---- rack thermal ------------------------------------------------------
    "Cj": Param(60.0, "kJ/K", A, "Heat capacity of the GPU/cold-plate lump of one rack."),
    "Cc": Param(84.0, "kJ/K", A, "Heat capacity of the coolant lump inside one rack."),
    "R0": Param(0.20, "K/kW", A, "GPU-to-coolant resistance at reference flow mref."),
    "mref": Param(2.4, "kg/s", A, "Reference rack flow for R0 (about 10 K rise at 100 kW)."),
    "r_exp": Param(0.8, "-", "Dittus-Boelter turbulent convection, h ~ Re^0.8",
                   "Needs a proper citation (e.g. Incropera) and a check that cold-plate flow is turbulent."),
    # ---- CDU heat exchanger -----------------------------------------------
    "UA0": Param(160.0, "kW/K", A, "Plate HX conductance at reference flows on both sides."),
    "ms_ref": Param(9.6, "kg/s", A, "Secondary reference flow for UA0."),
    "mp_ref": Param(9.6, "kg/s", A, "Primary reference flow for UA0."),
    "tau_hx": Param(15.0, "s", A, "First-order lag of HX outlet temperature (metal + fluid hold-up)."),
    # ---- primary (facility) side ------------------------------------------
    "mp_max": Param(19.2, "kg/s", A, "Facility flow through the CDU with the primary valve fully open."),
    "rangeability": Param(50.0, "-", "Typical equal-percentage control valve (vendor catalogues)",
                          "Inherent characteristic only; installed characteristic (valve authority) ignored."),
    "P_fwp_max": Param(3.0, "kW", A, "Facility-side pumping power attributed to this CDU at mp_max (affinity law ~ m^3)."),
    "cop_a": Param(4.0, "-", A, "Chiller-proxy COP at T_fw = 30 C."),
    "cop_b": Param(0.15, "1/K", A, "Chiller-proxy COP slope per K of facility supply temperature."),
    # ---- transport delays ---------------------------------------------------
    "M_sup": Param(115.2, "kg", A, "Coolant mass in the supply pipe (12 s transit at 9.6 kg/s). Decision D5: transit time = M / flow."),
    "M_ret": Param(115.2, "kg", A, "Coolant mass in the return pipe (12 s transit at 9.6 kg/s)."),
    "n_cells": Param(12, "-", A, "Well-mixed cells per pipe (tanks in series). Front spread sigma = transit / sqrt(n_cells)."),
    # ---- actuator limits ----------------------------------------------------
    "w_min": Param(0.30, "-", A, "Minimum pump speed (fraction of rated)."),
    "w_max": Param(1.00, "-", A, ""),
    "v_min": Param(0.00, "-", A, "Primary valve; equal-% valve still passes mp_max/rangeability when 'closed'."),
    "v_max": Param(1.00, "-", A, ""),
    "u_min": Param(0.10, "-", A, "Minimum rack valve opening (avoids dead-heading a rack)."),
    "u_max": Param(1.00, "-", A, ""),
    "w_rate": Param(0.10, "1/s", A, "Pump speed slew limit (VFD ramp)."),
    "v_rate": Param(1 / 30, "1/s", A, "Primary valve stroke 30 s full travel."),
    "u_rate": Param(1 / 20, "1/s", A, "Rack valve stroke 20 s full travel."),
    # ---- sensor noise (used by the simulation harness, not by the physics) -
    "noise_T": Param(0.1, "K (1 sigma)", A, "Temperature sensors (RTD/thermistor class). Check against a sensor datasheet."),
    "noise_flow_rel": Param(0.02, "- (1 sigma)", A, "Flow meters, relative."),
    "noise_dp_rel": Param(0.01, "- (1 sigma)", A, "Differential pressure, relative."),
    "noise_Q_rel": Param(0.01, "- (1 sigma)", A, "Rack power from PDU metering, relative."),
    # ---- limits used by metrics / controllers (not by the physics) ---------
    "T_gpu_max": Param(85.0, "C", A, "GPU lump temperature limit. Replace with a datasheet value."),
}


def values(overrides: dict[str, float] | None = None) -> dict[str, float]:
    """Plain {name: value} dict, optionally with overrides (used for faults / mismatch tests)."""
    p = {k: v.value for k, v in PARAMS.items()}
    if overrides:
        unknown = set(overrides) - set(p)
        if unknown:
            raise KeyError(f"unknown parameters: {sorted(unknown)}")
        p.update(overrides)
    return p


def table_markdown() -> str:
    rows = ["| Name | Value | Unit | Source | Note |", "| --- | --- | --- | --- | --- |"]
    for k, v in PARAMS.items():
        rows.append(f"| `{k}` | {v.value:g} | {v.unit} | {v.source} | {v.note} |")
    n_assumed = sum(v.source == A for v in PARAMS.values())
    head = (f"# Plant parameters\n\nGenerated by `python -m plant.params`. "
            f"{n_assumed} of {len(PARAMS)} values are ASSUMED and must be sourced or justified.\n\n")
    return head + "\n".join(rows) + "\n"


if __name__ == "__main__":
    print(table_markdown(), end="")
