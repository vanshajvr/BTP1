"""Closed-loop simulation harness shared by all controllers.

One step at time t = k*dt:
  1. sensors read the plant at t (+ noise); the rack loads and T_fw read are those of the current input
  2. the controller gets (meas, forecast) and returns a command; its wall-clock time is recorded
  3. faults scheduled at or before t are applied (hidden from the controller)
  4. the plant advances to t + dt with the scenario inputs held over [t, t + dt)
  5. the TRUE plant signals at t + dt (and powers over the step) are logged for metrics
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from plant import NOMINAL_POS, SENSORS, Plant, values
from plant.params import N_RACKS
from sim.interface import Controller, make_context
from sim.scenarios import Scenario

FORECAST_MODES = ("none", "persistence", "perfect")


@dataclass
class RunLog:
    controller: str
    scenario: str
    split: str
    seed: int
    forecast: str
    dt: float
    data: dict = field(default_factory=dict)   # name -> array, first axis = time step

    def __getitem__(self, k):
        return self.data[k]

    def save(self, path):
        meta = dict(controller=self.controller, scenario=self.scenario, split=self.split,
                    seed=self.seed, forecast=self.forecast, dt=self.dt)
        np.savez_compressed(path, **self.data, **{f"meta_{k}": np.array(v) for k, v in meta.items()})


def add_noise(meas: dict, rng: np.random.Generator, p: dict, scale: float) -> dict:
    if scale <= 0:
        return meas
    m = dict(meas)
    nT = p["noise_T"] * scale
    for k in ("T_gpu", "T_rack_out"):
        m[k] = m[k] + nT * rng.standard_normal(N_RACKS)
    for k in ("T_rack_in", "T_cdu_sup", "T_cdu_ret", "T_fw"):
        m[k] = m[k] + nT * rng.standard_normal()
    m["m_rack"] = m["m_rack"] * (1 + p["noise_flow_rel"] * scale * rng.standard_normal(N_RACKS))
    m["m_total"] = m["m_total"] * (1 + p["noise_flow_rel"] * scale * rng.standard_normal())
    m["dp_hdr"] = m["dp_hdr"] * (1 + p["noise_dp_rel"] * scale * rng.standard_normal())
    m["Q_rack"] = m["Q_rack"] * (1 + p["noise_Q_rel"] * scale * rng.standard_normal(N_RACKS))
    return m


def make_forecast(mode: str, sc: Scenario, k: int, horizon: int, meas: dict):
    if mode == "none" or horizon == 0:
        return None
    if mode == "persistence":
        now = np.append(meas["Q_rack"], meas["T_fw"])
        return np.tile(now, (horizon, 1))
    if mode == "perfect":
        idx = np.minimum(np.arange(k, k + horizon), sc.n - 1)
        return np.column_stack([sc.Q[idx], sc.T_fw[idx]])
    raise ValueError(f"forecast must be one of {FORECAST_MODES}")


class Episode:
    """One closed-loop run, advanced one plant step at a time.

    `simulate` and the RL training environment (rl/env.py) both drive this class, so the environment an
    agent trains in is the evaluation harness itself, not a copy of it (tests/test_rl.py checks parity).
    """

    def __init__(self, sc: Scenario, seed: int = 0, forecast: str = "persistence", horizon: int = 60,
                 noise: bool = True, init_pos=NOMINAL_POS, plant_overrides: dict | None = None,
                 allow_heldout: bool = False):
        if sc.split == "heldout" and not allow_heldout:
            raise PermissionError(f"{sc.name} is a locked held-out scenario; only the final report may run it")
        if forecast not in FORECAST_MODES:
            raise ValueError(f"forecast must be one of {FORECAST_MODES}")
        self.sc, self.seed, self.forecast_mode, self.horizon, self.noise = sc, seed, forecast, horizon, noise
        self.p = values(plant_overrides)                 # fresh copy: faults never leak between runs
        self.pl = Plant(params=self.p, dt=sc.dt)
        self.rng = np.random.default_rng([sc.seed, seed])  # sensor noise stream
        self.pl.reset(init_pos, sc.Q[0], sc.T_fw[0])
        self.ctx = make_context(sc.dt, horizon if forecast != "none" else 0)
        self.pending = sorted(sc.events, key=lambda e: e.t)
        self.H0 = self.p["H0"]
        self.k = 0
        self.meas = self._read(0)

    @property
    def n(self) -> int:
        return self.sc.n

    @property
    def done(self) -> bool:
        return self.k >= self.sc.n

    def _read(self, k):
        m = self.pl.measure()
        m["Q_rack"], m["T_fw"] = self.sc.Q[k].copy(), float(self.sc.T_fw[k])
        return add_noise(m, self.rng, self.p, self.sc.noise_scale if self.noise else 0.0)

    def forecast(self):
        return make_forecast(self.forecast_mode, self.sc, self.k, self.horizon, self.meas)

    def step(self, cmd) -> dict:
        """Apply `cmd` over [t, t + dt). Returns the true plant diagnostics at t + dt; `self.meas` becomes
        the (noisy) sensor reading at t + dt, or stays at the last reading when the episode ends."""
        if self.done:
            raise RuntimeError("episode finished")
        sc, k = self.sc, self.k
        t = k * sc.dt
        cmd = np.asarray(cmd, float)
        if cmd.shape != (6,) or not np.all(np.isfinite(cmd)):
            raise ValueError(f"invalid command at t={t}: {cmd}")
        while self.pending and self.pending[0].t <= t:
            ev = self.pending.pop(0)
            if ev.kind == "pump_degrade":
                self.p["H0"] = self.H0 * (1.0 - ev.value)
            elif ev.kind == "stick":
                self.pl.stick(ev.index)
            else:
                raise ValueError(ev.kind)
        self.pl.step(cmd, sc.Q[k], sc.T_fw[k])
        d = self.pl.diagnostics()
        self.k += 1
        if self.k < sc.n:
            self.meas = self._read(self.k)
            assert set(self.meas) == set(SENSORS)
        return d


def simulate(controller: Controller, sc: Scenario, seed: int = 0, forecast: str = "persistence",
             horizon: int = 60, noise: bool = True, init_pos=NOMINAL_POS,
             plant_overrides: dict | None = None, allow_heldout: bool = False) -> RunLog:
    """plant_overrides: true-plant parameters that differ from the design values (mismatch and
    robustness tests). Controllers are never told; their Context still carries the design values.
    allow_heldout: held-out scenarios run only when this is True (final evaluation only)."""
    ep = Episode(sc, seed, forecast, horizon, noise, init_pos, plant_overrides, allow_heldout)
    controller.reset(ep.meas, ep.ctx)
    n = sc.n
    log = {k: np.empty((n, N_RACKS)) for k in ("T_gpu", "T_gpu_meas", "m_rack", "Q")}
    log.update({k: np.empty((n, 6)) for k in ("pos", "cmd")})
    log.update({k: np.empty(n) for k in ("t", "T_cdu_sup", "T_cdu_ret", "T_rack_in", "T_fw", "m_total",
                                         "dp_hdr", "P_pump", "P_fw_pump", "P_chiller", "q_hx", "compute_s")})
    for k in range(n):
        t = k * sc.dt
        fc = ep.forecast()
        t0 = time.perf_counter()
        cmd = np.asarray(controller.act(ep.meas, fc), float)
        log["compute_s"][k] = time.perf_counter() - t0
        if cmd.shape != (6,) or not np.all(np.isfinite(cmd)):
            raise ValueError(f"{controller.name} returned an invalid command at t={t}: {cmd}")
        log["T_gpu_meas"][k] = ep.meas["T_gpu"]
        log["cmd"][k] = cmd
        d = ep.step(cmd)
        log["t"][k] = t + sc.dt
        for key in ("T_gpu", "m_rack", "pos", "T_cdu_sup", "T_cdu_ret", "T_rack_in", "m_total", "dp_hdr",
                    "P_pump", "P_fw_pump", "P_chiller", "q_hx"):
            log[key][k] = d[key]
        log["Q"][k], log["T_fw"][k] = sc.Q[k], sc.T_fw[k]
    return RunLog(controller.name, sc.name, sc.split, seed, forecast, sc.dt, log)
