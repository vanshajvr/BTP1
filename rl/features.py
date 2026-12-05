"""What the RL agent sees and how its actions become commands (Phase 5).

Shared by the training environment (rl/env.py) and the deployed controller (controllers/rl.py), so the
agent is evaluated on exactly the observation and action mapping it was trained with.

Information: only the sensor dict every controller gets (plant.SENSORS) plus the agent's own previous
command. No forecast is used: in the default harness the forecast is persistence, which repeats the measured
loads already in the observation (and in Phase 4 a perfect forecast did not help MPC).

Timing (decision D2): the agent decides every TS = 5 plant steps and the command is held in between. The
readings of the 5 s since the last decision are averaged, which cuts sensor noise by about sqrt(5).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from plant.params import N_RACKS

TS = 5                       # plant steps per decision (action repeat, D2)

# Fixed observation scaling (nominal operating point at NOMINAL_POS, 100 kW per rack, 30 C facility water,
# rounded). Fixed rather than running statistics, so a trained policy is a plain function of the sensors.
T_GPU_REF, T_GPU_SPAN = 75.0, 10.0
T_LOOP_REF, T_LOOP_SPAN = 40.0, 10.0
M_RACK_NOM, M_TOTAL_NOM, DP_NOM = 2.4, 9.6, 58.0
Q_NOM, T_FW_REF, T_FW_SPAN = 100.0, 30.0, 4.0

OBS_NAMES = (
    [f"T_gpu_{i}" for i in range(N_RACKS)] + [f"dT_gpu_{i}" for i in range(N_RACKS)]
    + [f"T_rack_out_{i}" for i in range(N_RACKS)] + ["T_rack_in", "T_cdu_sup", "T_cdu_ret"]
    + [f"m_rack_{i}" for i in range(N_RACKS)] + ["m_total", "dp_hdr"]
    + [f"pos_{i}" for i in range(6)] + [f"cmd_{i}" for i in range(6)]
    + [f"Q_{i}" for i in range(N_RACKS)] + [f"dQ_{i}" for i in range(N_RACKS)] + ["T_fw"]
)
N_OBS = len(OBS_NAMES)
N_ACT = 6
OBS_CLIP = 10.0


@dataclass
class EnvConfig:
    """Design choices of the agent's interface. Stored inside every exported policy."""
    action_mode: str = "incremental"   # "incremental": a moves the command by a * max step; "absolute": a maps to [lo, hi]
    max_step_frac: float = 1.0         # incremental only: max move per decision as a fraction of rate limit * TS
    reward_scale: float = 1000.0       # reward = -reward_scale * shared stage cost (+ shaping below)
    margin_K: float = 0.0              # shaping: quadratic penalty when true T_gpu > T_gpu_max - margin_K (0 = off)
    margin_w: float = 0.0              # weight of that penalty, reward units per K^2 per decision per rack
    smooth_w: float = 0.0              # penalty on command change per decision (sum of squares in [-1, 1] units)
    reward_floor: float = 0.0          # >0: per-decision reward is capped below at -reward_floor (bounded critic targets)

    def to_dict(self):
        return dict(self.__dict__)


def scale_pos(pos, lo, hi):
    return 2.0 * (np.asarray(pos) - lo) / (hi - lo) - 1.0


@dataclass
class AgentCore:
    """Window of readings, previous command, observation and action mapping."""
    cfg: EnvConfig
    lo: np.ndarray
    hi: np.ndarray
    rate: np.ndarray
    window: list = field(default_factory=list)

    def reset(self, meas: dict) -> None:
        self.cmd = np.clip(np.asarray(meas["pos"], float).copy(), self.lo, self.hi)   # bumpless start
        self.window = [meas]
        self.prev_T = np.asarray(meas["T_gpu"], float).copy()
        self.prev_Q = np.asarray(meas["Q_rack"], float).copy()

    def observe(self, meas: dict) -> None:
        self.window.append(meas)
        if len(self.window) > TS:
            self.window.pop(0)

    def observation(self) -> np.ndarray:
        w = self.window
        mean = lambda k: np.mean([np.asarray(m[k], float) for m in w], axis=0)  # noqa: E731
        last = w[-1]
        T = mean("T_gpu")
        Q = np.asarray(last["Q_rack"], float)
        obs = np.concatenate([
            (T - T_GPU_REF) / T_GPU_SPAN,
            (T - self.prev_T) / 2.0,
            (mean("T_rack_out") - T_LOOP_REF) / T_LOOP_SPAN,
            (np.array([mean("T_rack_in"), mean("T_cdu_sup"), mean("T_cdu_ret")]) - T_LOOP_REF) / T_LOOP_SPAN,
            mean("m_rack") / M_RACK_NOM - 1.0,
            [mean("m_total") / M_TOTAL_NOM - 1.0, mean("dp_hdr") / DP_NOM - 1.0],
            scale_pos(last["pos"], self.lo, self.hi),
            scale_pos(self.cmd, self.lo, self.hi),
            Q / Q_NOM - 1.0,
            (Q - self.prev_Q) / 20.0,
            [(float(last["T_fw"]) - T_FW_REF) / T_FW_SPAN],
        ])
        self.prev_T, self.prev_Q = T, Q
        return np.clip(obs, -OBS_CLIP, OBS_CLIP).astype(np.float32)

    def command(self, a) -> np.ndarray:
        """Action in [-1, 1]^6 -> new held command. Rate limits are still applied by the actuators."""
        a = np.clip(np.asarray(a, float), -1.0, 1.0)
        if self.cfg.action_mode == "incremental":
            new = self.cmd + a * self.cfg.max_step_frac * self.rate * TS
        elif self.cfg.action_mode == "absolute":
            new = self.lo + 0.5 * (a + 1.0) * (self.hi - self.lo)
        else:
            raise ValueError(self.cfg.action_mode)
        new = np.clip(new, self.lo, self.hi)
        self.last_move = scale_pos(new, self.lo, self.hi) - scale_pos(self.cmd, self.lo, self.hi)
        self.cmd = new
        return new.copy()
