"""Open-loop reference policies. They bound the problem; they are not contenders.

- Constant: nominal commands forever (what happens with no control).
- MaxCooling: everything fully open (the coldest GPUs and the highest pump energy the plant allows).
"""
import numpy as np

from plant import NOMINAL_POS
from sim.interface import Controller


class Constant(Controller):
    name = "open_loop_nominal"

    def __init__(self, cmd=NOMINAL_POS):
        self.cmd = np.asarray(cmd, float)

    def act(self, meas, forecast):
        return self.cmd.copy()


class MaxCooling(Controller):
    name = "max_cooling"

    def act(self, meas, forecast):
        return self.ctx.cmd_hi.copy()


def lean_pump_speed(T_target: float = 80.0, Q: float = 100.0, T_fw: float = 30.0) -> float:
    """Slowest constant pump speed whose nominal-load steady state sits at T_target.

    Uses the nominal (design) parameters only, which a designer would have. Bisection on speed.
    """
    from plant import NOMINAL_POS, values
    from plant.model import make_layout, outputs, steady_state

    p = values()
    lay = make_layout(p)
    d = np.array([Q] * 4 + [T_fw])

    def T_at(w):
        pos = np.array(NOMINAL_POS, float)
        pos[0] = w
        return outputs(steady_state(pos, d, p, lay), pos, d, p, lay)["T_gpu"].max()

    lo, hi = p["w_min"], p["w_max"]
    if T_at(lo) <= T_target:
        return lo
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if T_at(mid) > T_target else (lo, mid)
    return hi


class LeanConstant(Controller):
    """Open loop at the lean pump speed: saves pump energy, but nothing reacts to transients."""
    name = "open_loop_lean"

    def __init__(self, T_target: float = 80.0):
        self.cmd = np.array(NOMINAL_POS, float)
        self.cmd[0] = lean_pump_speed(T_target)

    def act(self, meas, forecast):
        return self.cmd.copy()
