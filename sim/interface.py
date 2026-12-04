"""The contract every controller (PID, MPC, RL) implements.

A controller sees only:
- `meas`: the noisy sensor dict at time t (keys = plant.SENSORS),
- `forecast`: None, or an array (horizon, 5) of [Q1..Q4, T_fw] for t, t+dt, ... (persistence or perfect),
- `ctx`: public design information (dt, actuator ranges and rate limits, temperature limit).
It never sees the plant object, its parameters, its true state or fault flags.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from plant.model import CMD_NAMES, actuator_limits
from plant.params import values


@dataclass(frozen=True)
class Context:
    dt: float
    cmd_names: tuple
    cmd_lo: np.ndarray
    cmd_hi: np.ndarray
    cmd_rate: np.ndarray       # per second
    T_gpu_max: float
    horizon: int               # forecast length in steps (0 = no forecast)


def make_context(dt: float, horizon: int) -> Context:
    p = values()                # nominal datasheet-style values, never the faulted plant
    lo, hi, rate = actuator_limits(p)
    return Context(dt=dt, cmd_names=CMD_NAMES, cmd_lo=lo, cmd_hi=hi, cmd_rate=rate,
                   T_gpu_max=p["T_gpu_max"], horizon=horizon)


class Controller:
    name = "controller"

    def reset(self, meas: dict, ctx: Context) -> None:
        self.ctx = ctx

    def act(self, meas: dict, forecast: np.ndarray | None) -> np.ndarray:
        raise NotImplementedError
