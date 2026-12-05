"""Decentralised PID baseline in the structure CDUs and hydronic plants commonly use.

Loops (all PI; derivative left out because the sensors are noisy and the loops are delay-dominated):
1. Rack valves:   rack i valve <- GPU lump temperature of rack i            (one loop per rack)
2. Pump:          pump speed   <- supply-return header differential pressure  (inner loop)
3. dp reset:      dp setpoint  <- rack demand: most-open valve position (v1), plus temperature-based
                  requests from racks running hot (v2)                       (outer loop, slow)
4. Primary valve: facility valve <- CDU secondary supply temperature

Loops 2 and 4 follow CDU control modes described in CDU patents (pump PID on secondary differential
pressure; facility valve modulated on secondary supply temperature). Loop 3 is differential-pressure
reset from valve position (Hartman; the trim-and-respond idea of ASHRAE Guideline 36): keep the
most-open valve near a target opening so the pump makes no more pressure than the neediest rack uses.
The per-rack temperature valves (loop 1) are a design choice of this study. See docs/pid.md.

Versions (decision D7):
- v1: reset driven by valve position only.
- v2: demand_i = u_i + req_gain * max(0, T_i - T_gpu_sp - req_band), reset driven by max_i demand_i.
  A rack that runs hot raises the pump pressure even if its valve cannot open (Guideline 36 request logic
  also counts temperature requests). v2 was designed AFTER v1 failed the stuck-valve test; see docs/pid.md.

Anti-windup: back-calculation (Astrom and Hagglund), tracking the MEASURED actuator position, which also
covers rate limits and a stuck valve. Start-up is bumpless: integrators are set so the first commands
equal the measured positions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from plant.params import N_RACKS
from sim.interface import Controller

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
VERSIONS = ("v1", "v2")


@dataclass
class PI:
    """Discrete PI, standard form u = Kc (e + (1/Ti) int e dt), with back-calculation anti-windup.

    e = direction * (setpoint - measurement); direction = -1 for reverse action
    (measurement above setpoint should RAISE the output, as for a cooling valve).
    """
    Kc: float
    Ti: float
    lo: float
    hi: float
    direction: float = 1.0
    Tt: float | None = None        # tracking time constant; default Ti (a common PI choice)
    antiwindup: bool = True
    i: float = 0.0                 # integral part of the output

    def init(self, u_now: float, e_now: float = 0.0) -> None:
        """Bumpless start: the output equals u_now for the current error."""
        self.i = u_now - self.Kc * e_now

    def step(self, sp: float, y: float, dt: float, u_applied: float | None = None, kmult: float = 1.0) -> float:
        """kmult scales Kc for this step (gain scheduling); the integral is kept in output units,
        so changing the gain does not bump the output."""
        e = self.direction * (sp - y)
        Kc = self.Kc * kmult
        v = Kc * e + self.i                            # unsaturated output
        u = min(max(v, self.lo), self.hi)
        self.i += Kc * dt / self.Ti * e
        if self.antiwindup:
            actual = u if u_applied is None else u_applied
            Tt = max(self.Tt or self.Ti, dt)           # tracking gain dt/Tt <= 1 keeps the discrete loop stable
            self.i += dt / Tt * (actual - v)
        return u


def schedule_factor(table: dict | None, pos: float) -> float:
    """Gain-scheduling multiplier g(reference) / g(pos) from a static-gain table, clipped to [1/3, 3]."""
    if not table:
        return 1.0
    g = np.interp(pos, table["pos"], table["gain"])
    return float(np.clip(table["g_ref"] / g, 1 / 3, 3.0))


class CDUPID(Controller):
    def __init__(self, cfg: dict | None = None, schedules: dict | None = None, version: str = "v2"):
        if version not in VERSIONS:
            raise ValueError(version)
        if cfg is None:
            frozen = load_config(version)
            cfg, schedules = frozen["controller"], frozen.get("schedules")
        self.cfg = cfg
        self.version = version
        self.name = f"pid_{version}"
        use = cfg.get("gain_schedule", False) and schedules
        self.sched_rack = schedules["rack"] if use else None
        self.sched_prim = schedules["prim"] if use else None

    def reset(self, meas, ctx):
        super().reset(meas, ctx)
        c, lo, hi = self.cfg, ctx.cmd_lo, ctx.cmd_hi
        pos = meas["pos"]
        self.rack = [PI(c["rack_Kc"], c["rack_Ti"], lo[2 + i], hi[2 + i], direction=-1.0) for i in range(N_RACKS)]
        self.pump = PI(c["pump_Kc"], c["pump_Ti"], lo[0], hi[0], direction=1.0)
        self.reset_loop = PI(c["reset_Kc"], c["reset_Ti"], c["dp_min"], c["dp_max"], direction=-1.0)
        self.primary = PI(c["prim_Kc"], c["prim_Ti"], lo[1], hi[1], direction=-1.0)
        for i, loop in enumerate(self.rack):
            loop.init(pos[2 + i], -(c["T_gpu_sp"] - meas["T_gpu"][i]))
        self.dp_sp = float(np.clip(meas["dp_hdr"], c["dp_min"], c["dp_max"]))
        self.reset_loop.init(self.dp_sp, -(c["valve_target"] - self.demand(meas)))
        self.pump.init(pos[0], self.dp_sp - meas["dp_hdr"])
        self.primary.init(pos[1], -(c["T_sup_sp"] - meas["T_cdu_sup"]))

    def act(self, meas, forecast):
        c, dt, pos = self.cfg, self.ctx.dt, meas["pos"]
        cmd = np.empty(6)
        for i, loop in enumerate(self.rack):
            cmd[2 + i] = loop.step(c["T_gpu_sp"], meas["T_gpu"][i], dt, u_applied=pos[2 + i],
                                   kmult=schedule_factor(self.sched_rack, pos[2 + i]))
        self.dp_sp = self.reset_loop.step(c["valve_target"], self.demand(meas), dt)
        cmd[0] = self.pump.step(self.dp_sp, meas["dp_hdr"], dt, u_applied=pos[0])
        cmd[1] = self.primary.step(c["T_sup_sp"], meas["T_cdu_sup"], dt, u_applied=pos[1],
                                   kmult=schedule_factor(self.sched_prim, pos[1]))
        return cmd


    def demand(self, meas) -> float:
        """What the dp reset listens to: valve opening, plus temperature requests in v2."""
        u = meas["pos"][2:]
        if self.version == "v1":
            return float(u.max())
        c = self.cfg
        hot = np.clip(meas["T_gpu"] - c["T_gpu_sp"] - c["req_band"], 0, None)
        return float(np.max(u + c["req_gain"] * hot))


def load_config(version: str = "v2") -> dict:
    return json.loads((CONFIG_DIR / f"pid_{version}.json").read_text())
